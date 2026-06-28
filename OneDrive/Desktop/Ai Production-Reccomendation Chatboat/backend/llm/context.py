"""
Context Assembler — The Foundation Layer
=========================================
Every pipeline stage reads from and writes to a single EnrichedContext object.
This module builds that object from the raw message + session memory.

NEW FILE — Add to backend/llm/context.py
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


@dataclass
class ConversationTurn:
    """One user or assistant message with metadata."""
    role: str                   # "user" | "assistant"
    message: str
    timestamp: str = ""
    intent: str = ""
    situation: str = ""
    products_shown: list = field(default_factory=list)
    products_rejected: list = field(default_factory=list)
    products_interested: list = field(default_factory=list)


@dataclass
class EnrichedContext:
    """
    Single object that flows through the entire pipeline.
    
    Every stage enriches this — situation detector adds situation,
    intent classifier adds intent, extractor adds constraints, etc.
    """

    # ── Current turn ──
    raw_message: str
    session_id: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    # ── Conversation state ──
    history: list = field(default_factory=list)          # list[ConversationTurn]
    turn_count: int = 0

    # ── Situation (filled by situation detector) ──
    situation: str = ""                                   # beach_vacation, joining_college, etc.
    situation_confidence: float = 0.0
    primary_category: str = ""
    implied_categories: list = field(default_factory=list)
    implied_needs: list = field(default_factory=list)     # predicted product types
    occasion: str = ""                                    # leisure, professional, academic, fitness
    climate: str = ""
    persona: str = ""

    # ── Intent (filled by intent classifier) ──
    intent: str = ""                                      # RECOMMEND | COMPARE | FILTER | EXPLORE | FOLLOWUP | CHITCHAT
    intent_confidence: float = 0.0

    # ── Constraints (filled by extractor) ──
    hard_constraints: dict = field(default_factory=dict)  # price_max, price_min, brand, category, specs
    soft_preferences: list = field(default_factory=list)  # lightweight, waterproof, premium, etc.
    situational_tags: list = field(default_factory=list)  # beach, gym, outdoor, professional
    comparison_products: list = field(default_factory=list)

    # ── Memory (carried from session) ──
    budget_ceiling: Optional[float] = None
    budget_signal: str = ""                               # low | moderate | premium | luxury
    shown_products: list = field(default_factory=list)    # product IDs shown this session
    rejected_products: list = field(default_factory=list) # [{id, reason}]
    interested_products: list = field(default_factory=list)
    categories_explored: list = field(default_factory=list)
    brand_preferences: list = field(default_factory=list)
    brand_exclusions: list = field(default_factory=list)
    last_intent: str = ""

    # ── Retrieval plan (filled by query planner) ──
    retrieval_strategy: str = ""                          # structured | semantic | hybrid | none
    mongo_filters: dict = field(default_factory=dict)
    faiss_query: str = ""
    search_queries: list = field(default_factory=list)    # per-need queries for situational
    should_clarify: bool = False
    clarification_question: str = ""

    # ── Results (filled after retrieval) ──
    raw_mongo_results: list = field(default_factory=list)
    raw_faiss_results: list = field(default_factory=list)
    merged_results: list = field(default_factory=list)
    ranked_results: list = field(default_factory=list)
    final_products: list = field(default_factory=list)

    # ── Response ──
    response_text: str = ""
    fallback_used: bool = False
    fallback_tier: int = 0                                # 0=none, 1=no gemini, 2=relaxed, 3=empty
    gemini_calls: int = 0


# ─────────────────────────────────────────────────────────
# CONTEXT ASSEMBLY
# ─────────────────────────────────────────────────────────

def assemble_context(
    message: str,
    session_id: str,
    session_memory: dict | None = None,
) -> EnrichedContext:
    """
    Build the enriched context from raw message + session memory.
    This is the FIRST call in every pipeline run.
    """
    mem = session_memory or {}

    ctx = EnrichedContext(
        raw_message=message.strip(),
        session_id=session_id,
    )

    # Restore history
    ctx.history = mem.get("history", [])
    ctx.turn_count = len(ctx.history) // 2  # user+assistant pairs

    # Restore session state
    ctx.budget_ceiling = mem.get("budget_ceiling")
    ctx.budget_signal = mem.get("budget_signal", "")
    ctx.shown_products = mem.get("shown_products", [])
    ctx.rejected_products = mem.get("rejected_products", [])
    ctx.interested_products = mem.get("interested_products", [])
    ctx.categories_explored = mem.get("categories_explored", [])
    ctx.brand_preferences = mem.get("brand_preferences", [])
    ctx.brand_exclusions = mem.get("brand_exclusions", [])
    ctx.last_intent = mem.get("last_intent", "")

    # Carry forward situation from earlier turns (sticky within session)
    ctx.situation = mem.get("situation", "")
    ctx.situation_confidence = mem.get("situation_confidence", 0.0)
    ctx.primary_category = mem.get("primary_category", "")
    ctx.implied_categories = mem.get("implied_categories", [])
    ctx.implied_needs = mem.get("implied_needs", [])
    ctx.soft_preferences = mem.get("soft_preferences", [])

    return ctx


def context_summary_for_llm(ctx: EnrichedContext, max_turns: int = 6) -> str:
    """
    Compact text summary of conversation state for Gemini prompts.
    Keeps tokens low while giving full context.
    """
    parts = []

    # Recent conversation
    recent = ctx.history[-max_turns:] if ctx.history else []
    if recent:
        lines = []
        for t in recent:
            if isinstance(t, dict):
                role = "User" if t.get("role") == "user" else "Assistant"
                msg = t.get("message", "")[:200]
                lines.append(f"{role}: {msg}")
                shown = t.get("products_shown", [])
                if shown:
                    lines.append(f"  [Showed: {', '.join(str(s) for s in shown[:4])}]")
            elif isinstance(t, ConversationTurn):
                role = "User" if t.role == "user" else "Assistant"
                lines.append(f"{role}: {t.message[:200]}")
        parts.append("Recent conversation:\n" + "\n".join(lines))

    # Active situation
    if ctx.situation:
        parts.append(f"Active situation: {ctx.situation} (confidence: {ctx.situation_confidence:.2f})")
        if ctx.implied_needs:
            parts.append(f"Predicted needs: {', '.join(ctx.implied_needs[:6])}")

    # Known constraints
    prefs = []
    if ctx.budget_ceiling:
        prefs.append(f"Budget: ≤₹{ctx.budget_ceiling:,.0f}")
    elif ctx.budget_signal:
        prefs.append(f"Budget signal: {ctx.budget_signal}")
    if ctx.brand_preferences:
        prefs.append(f"Preferred brands: {', '.join(ctx.brand_preferences)}")
    if ctx.brand_exclusions:
        prefs.append(f"Excluded brands: {', '.join(ctx.brand_exclusions)}")
    if ctx.categories_explored:
        prefs.append(f"Categories explored: {', '.join(ctx.categories_explored)}")
    if ctx.soft_preferences:
        prefs.append(f"Preferences: {', '.join(ctx.soft_preferences[:5])}")
    if prefs:
        parts.append("Known preferences:\n" + "\n".join(prefs))

    if ctx.shown_products:
        parts.append(f"Products already shown: {len(ctx.shown_products)} items")

    return "\n\n".join(parts) if parts else "No prior context — fresh session."
