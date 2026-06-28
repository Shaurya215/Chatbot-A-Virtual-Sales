"""
Enhanced Session Memory
========================
Structured session state enabling natural follow-ups:
  "show cheaper"  → knows last price shown
  "only Dell"     → applies brand filter to current category
  "compare these" → knows which products were just shown

In-memory dict store. For production: swap to Redis with TTL.

MODIFIED FILE — Replace backend/llm/memory.py
"""

import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── In-memory store (swap to Redis for production) ──
_sessions: dict[str, dict] = {}
SESSION_TTL = 30 * 60  # 30 minutes


def _cleanup():
    now = time.time()
    expired = [sid for sid, d in _sessions.items() if now - d.get("_ts", 0) > SESSION_TTL]
    for sid in expired:
        del _sessions[sid]


def get_session(session_id: str) -> dict:
    """Get session memory. Returns empty dict for new sessions."""
    _cleanup()
    s = _sessions.get(session_id, {})
    if s:
        s["_ts"] = time.time()
    return s


def save_session(session_id: str, mem: dict):
    """Save session memory."""
    mem["_ts"] = time.time()
    _sessions[session_id] = mem


def clear_session(session_id: str):
    _sessions.pop(session_id, None)


def update_after_response(
    session_id: str,
    user_message: str,
    response_text: str,
    intent: str,
    situation: str = "",
    situation_confidence: float = 0.0,
    primary_category: str = "",
    implied_categories: list | None = None,
    implied_needs: list | None = None,
    products_shown: list[dict] | None = None,
    budget_ceiling: Optional[float] = None,
    budget_signal: str = "",
    hard_constraints: dict | None = None,
    soft_preferences: list | None = None,
    brand_preferences: list | None = None,
    brand_exclusions: list | None = None,
    categories_explored: list | None = None,
):
    """Update session memory after a complete request/response cycle."""
    mem = get_session(session_id)

    # ── History (last 12 turns = 6 exchanges) ──
    history = mem.get("history", [])
    history.append({"role": "user", "message": user_message[:400], "ts": time.time(), "intent": intent})

    shown_ids = []
    if products_shown:
        shown_ids = [str(p.get("_id", p.get("id", p.get("name", "")[:30]))) for p in products_shown[:10]]
    history.append({"role": "assistant", "message": response_text[:400], "ts": time.time(), "products_shown": shown_ids})
    mem["history"] = history[-12:]

    # ── Situation (sticky) ──
    if situation and situation_confidence > mem.get("situation_confidence", 0):
        mem["situation"] = situation
        mem["situation_confidence"] = situation_confidence
    if implied_needs:
        mem["implied_needs"] = implied_needs
    if implied_categories:
        mem["implied_categories"] = implied_categories
    if primary_category:
        mem["primary_category"] = primary_category

    # ── Products shown ──
    all_shown = set(mem.get("shown_products", []))
    all_shown.update(shown_ids)
    mem["shown_products"] = list(all_shown)[-50:]  # Keep last 50

    # ── Budget ──
    if budget_ceiling: mem["budget_ceiling"] = budget_ceiling
    if budget_signal: mem["budget_signal"] = budget_signal

    # ── Preferences ──
    if soft_preferences:
        existing = set(mem.get("soft_preferences", []))
        existing.update(soft_preferences)
        mem["soft_preferences"] = list(existing)
    if brand_preferences:
        existing = set(mem.get("brand_preferences", []))
        existing.update(brand_preferences)
        mem["brand_preferences"] = list(existing)
    if brand_exclusions:
        existing = set(mem.get("brand_exclusions", []))
        existing.update(brand_exclusions)
        mem["brand_exclusions"] = list(existing)

    # ── Categories ──
    cats = set(mem.get("categories_explored", []))
    if primary_category: cats.add(primary_category)
    if categories_explored: cats.update(categories_explored)
    mem["categories_explored"] = list(cats)

    # ── Last intent ──
    mem["last_intent"] = intent

    # ── Preference signals (implicit feedback) ──
    signals = mem.get("preference_signals", {})
    ml = user_message.lower()
    if any(w in ml for w in ["cheaper", "budget", "affordable", "less expensive"]):
        signals["price_sensitivity"] = signals.get("price_sensitivity", 0) + 1
    if any(w in ml for w in ["premium", "best", "high end", "top"]):
        signals["quality_seeking"] = signals.get("quality_seeking", 0) + 1
    if any(w in ml for w in ["camera", "photo", "photography"]):
        signals["camera_priority"] = signals.get("camera_priority", 0) + 1
    if any(w in ml for w in ["gaming", "game", "fps"]):
        signals["gaming_priority"] = signals.get("gaming_priority", 0) + 1
    mem["preference_signals"] = signals

    save_session(session_id, mem)
    logger.info(f"Memory updated: session={session_id}, shown={len(mem.get('shown_products', []))}")
