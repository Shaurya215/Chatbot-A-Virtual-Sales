"""
backend/llm/pipeline.py  [FULLY UPGRADED — v4 Context-Aware]

NEW CAPABILITIES:
  1. Context Builder   — reads structured memory, resolves follow-ups
  2. Follow-up Engine  — asks ONE smart question when info is incomplete
  3. Situation Path    — handles life events, predicts needs, multi-category search
  4. Compare Path      — database-driven comparison, handles not-found gracefully
  5. Preference Signals— "show cheaper", "only Dell" resolved from session context
  6. Memory Update     — writes entities back to structured context every turn
  7. Anti-hallucination— NEVER invents products, always falls back to DB results

Pipeline stages:
  User Message
  → Context Builder (read session memory)
  → Intent Detection (rule-based fast path first)
  → [CHITCHAT]    → static response, 0 LLM calls
  → [UNCLEAR]     → static follow-up, 0 LLM calls
  → [SITUATIONAL] → situation.py → parallel multi-need search → situation response
  → [COMPARE]     → extract names → MongoDB lookup → Gemini comparison
  → [RECOMMEND/FILTER]
      → Follow-up check (ask if incomplete)
      → Entity Extraction
      → Follow-up override (cheaper/brand/category from context)
      → MongoDB + FAISS parallel
      → Merge + Hard filter + Rank
      → Gemini response (database-only)
  → Memory Update
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from pymongo.errors import PyMongoError

from backend.database import get_collection
from backend.faiss_search import is_loaded, semantic_search
from backend.llm.extractor import ExtractedQuery, extract_query
from backend.llm.intent import IntentResult, classify_intent
from backend.llm.memory import SessionContext, memory
from backend.llm.responder import (
    generate_comparison,
    generate_response,
    generate_situation_response,
)
from backend.llm.situation import SituationContext, detect_situation
from backend.merger import merge_and_rerank

logger = logging.getLogger(__name__)

MONGO_MIN_RESULTS = 3
FAISS_TOP_K       = 15
MONGO_LIMIT       = 20
FINAL_TOP_K       = 5
PIPELINE_TIMEOUT  = 40   # seconds


# ── Static responses (zero Gemini calls) ──────────────────────────────────────

_CHITCHAT_RESPONSES = [
    "Hi there! 👋 I'm your shopping assistant. What are you looking for today?",
    "Hello! Tell me what you need and I'll find the best options from our catalog.",
    "Hey! Ready to help. What product are you shopping for?",
]
_CHITCHAT_IDX = 0

_UNCLEAR_RESPONSES = [
    "Could you be more specific? For example: 'phone under ₹30,000' or 'laptop for coding'.",
    "I'd love to help! What category (phone, laptop, clothing, fitness, gaming) and budget?",
    "Can you share more details — what product and your price range?",
]
_UNCLEAR_IDX = 0


# ── Preference signal detection ────────────────────────────────────────────────

_PREFERENCE_SIGNALS = {
    "cheaper":   ["cheaper", "less expensive", "affordable", "lower price", "budget"],
    "premium":   ["premium", "high end", "best quality", "luxury", "more expensive"],
    "lighter":   ["lighter", "lightweight", "portable", "easy to carry"],
    "durable":   ["durable", "long lasting", "tough", "sturdy"],
    "camera":    ["better camera", "good camera", "camera quality"],
    "battery":   ["better battery", "long battery", "more battery"],
    "faster":    ["faster", "more powerful", "better performance"],
}

def _detect_preference_signals(message: str) -> list[str]:
    m = message.lower()
    return [sig for sig, triggers in _PREFERENCE_SIGNALS.items()
            if any(t in m for t in triggers)]


# ── Information completeness checker ──────────────────────────────────────────

_INCOMPLETE_RULES = [
    # (pattern, missing_info, followup_template)
    (
        r"^(i need|i want|suggest|recommend|give me)\s+a\s+laptop\s*\.?\s*$",
        "budget and use case",
        "What's your budget for the laptop — under ₹50k, ₹50k–₹80k, or above ₹80k? And will you use it for coding, gaming, or general use?"
    ),
    (
        r"^(i need|i want|suggest|recommend|give me)\s+a\s+phone\s*\.?\s*$",
        "budget and priority",
        "What's your budget — under ₹20k, ₹20k–₹40k, or above ₹40k? And what matters most: camera, battery, or performance?"
    ),
    (
        r"^(suggest|recommend|show)\s+(me\s+)?shoes\s*\.?\s*$",
        "type of shoes",
        "Are you looking for running shoes, casual sneakers, or formal footwear?"
    ),
]

def _check_completeness(message: str, ctx: SessionContext) -> Optional[str]:
    """
    Return a follow-up question if the request is incomplete AND
    the session context doesn't already have the missing info.
    Returns None if enough info is available to search.
    """
    m = message.lower().strip()

    for pattern, missing, followup in _INCOMPLETE_RULES:
        if re.search(pattern, m):
            # Don't ask if session already has budget
            if "budget" in missing and ctx.budget_ceiling:
                return None
            logger.info("Completeness check failed: missing '%s'", missing)
            return followup

    return None


# ── Result dataclass ───────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    session_id:      str
    response:        str
    intent:          str
    products:        list[dict]     = field(default_factory=list)
    extracted_query: Optional[dict] = None
    sources_used:    list[str]      = field(default_factory=list)
    follow_up:       Optional[str]  = None
    situation:       Optional[dict] = None


# ── Async retrieval helpers ────────────────────────────────────────────────────

async def _async_mongo(
    category: Optional[str],
    brand:    Optional[str],
    min_price: Optional[float],
    max_price: Optional[float],
    min_rating: Optional[float],
    tags: Optional[list] = None,
) -> list[dict]:
    def _sync():
        q: dict = {}
        if category:
            q["category"] = {"$regex": f"^{category}$", "$options": "i"}
        if brand:
            q["brand"] = {"$regex": brand, "$options": "i"}
        pf: dict = {}
        if min_price is not None: pf["$gte"] = min_price
        if max_price is not None: pf["$lte"] = max_price
        if pf: q["price"] = pf
        if min_rating is not None: q["rating"] = {"$gte": min_rating}
        if tags: q["tags"] = {"$in": tags}

        try:
            docs = list(
                get_collection().find(q, {"_id": 0})
                .sort("rating", -1).limit(MONGO_LIMIT)
            )
            logger.info("MONGO | query=%s found=%d", q, len(docs))
            return docs
        except PyMongoError as exc:
            logger.error("MongoDB error: %s", exc)
            return []
    return await asyncio.get_event_loop().run_in_executor(None, _sync)


async def _async_faiss(keywords: str, category: Optional[str] = None) -> list[dict]:
    if not is_loaded() or not keywords:
        return []
    def _sync():
        r = semantic_search(query=keywords, top_k=FAISS_TOP_K, category_filter=category)
        logger.info("FAISS | query='%s' cat=%s found=%d", keywords[:50], category, len(r))
        return r
    return await asyncio.get_event_loop().run_in_executor(None, _sync)


async def _run_extraction(message: str, history: list[dict]) -> ExtractedQuery:
    return await asyncio.get_event_loop().run_in_executor(None, extract_query, message, history)


async def _run_situation(message: str, history: list[dict]) -> SituationContext:
    return await asyncio.get_event_loop().run_in_executor(None, detect_situation, message, history)


# ── Fallback response (no LLM, database products only) ────────────────────────

def _fallback_response(products: list[dict]) -> str:
    if not products:
        return (
            "I searched our catalog but couldn't find matching products. "
            "Try adjusting your budget or category!"
        )
    lines = ["Here are the top matches from our catalog:\n"]
    for i, p in enumerate(products[:3], 1):
        lines.append(
            f"{i}. **{p.get('name')}** by {p.get('brand')} "
            f"— ₹{p.get('price', 0):,} | ⭐{p.get('rating')}"
        )
    lines.append("\nWould you like more details or a different category?")
    return "\n".join(lines)


# ── Follow-up override resolver ────────────────────────────────────────────────

def _apply_followup_overrides(extracted: ExtractedQuery, message: str, ctx: SessionContext) -> ExtractedQuery:
    """
    Resolve follow-up modifiers against session context.
    "show cheaper" → lower budget from session
    "only Dell"    → add brand filter
    """
    m = message.lower()

    if any(kw in m for kw in ["cheaper", "more affordable", "lower budget"]):
        if ctx.budget_ceiling:
            extracted.max_price = ctx.budget_ceiling * 0.75
            logger.info("Follow-up: budget tightened ₹%s → ₹%s",
                        ctx.budget_ceiling, extracted.max_price)

    elif any(kw in m for kw in ["premium", "high end", "more budget"]):
        if ctx.budget_ceiling:
            extracted.max_price = ctx.budget_ceiling * 1.5

    brand_match = re.search(r"\bonly\s+(\w+)\b", m)
    if brand_match:
        extracted.brand = brand_match.group(1).title()
        logger.info("Follow-up: brand override → %s", extracted.brand)

    # Inherit session values if not in current message
    if not extracted.max_price and ctx.budget_ceiling:
        extracted.max_price = ctx.budget_ceiling
    if not extracted.category and ctx.preferred_category:
        extracted.category = ctx.preferred_category

    return extracted


# ── Situational pipeline path ──────────────────────────────────────────────────

async def _handle_situational(
    message: str, session_id: str, situation: SituationContext,
    history: list[dict], ctx: SessionContext,
) -> PipelineResult:
    """
    Multi-need parallel search for situational queries.
    Retrieves products across all predicted categories simultaneously.
    """
    logger.info("SITUATIONAL PATH | sit=%s needs=%d",
                situation.situation_key, len(situation.predicted_needs))

    budget = ctx.budget_ceiling

    # Build parallel search tasks — one per predicted need
    tasks = []
    need_map = []
    for need in situation.predicted_needs[:3]:
        tasks.append(_async_faiss(need.keywords, need.category))
        tasks.append(_async_mongo(
            category=need.category, brand=None,
            min_price=None, max_price=budget,
            min_rating=None, tags=need.tags,
        ))
        need_map.append(need)

    all_results = await asyncio.gather(*tasks)

    # Merge per-need results
    all_products: list[dict] = []
    sources_used: list[str]  = []

    for i, need in enumerate(need_map):
        faiss_res = all_results[i * 2]
        mongo_res = all_results[i * 2 + 1]

        if faiss_res: sources_used.append("faiss")
        if mongo_res: sources_used.append("mongodb")

        merged = merge_and_rerank(
            mongo_results=mongo_res,
            faiss_results=faiss_res,
            category=need.category,
            min_price=None,
            max_price=budget,
            top_k=2,
        )
        all_products.extend(merged)

    # Deduplicate global product list
    seen: set = set()
    deduped = []
    for p in all_products:
        pid = p.get("id", "")
        if pid and pid not in seen:
            seen.add(pid)
            deduped.append(p)

    # Remove already-shown products
    shown = memory.get_shown_ids(session_id)
    fresh = [p for p in deduped if p.get("id") not in shown]
    final_products = (fresh or deduped)[:FINAL_TOP_K + 2]

    logger.info("SITUATIONAL | final=%d products", len(final_products))

    # Generate situation-specific response
    response = await asyncio.get_event_loop().run_in_executor(
        None,
        generate_situation_response,
        message,
        situation.situation_label or "Your situation",
        situation.response_context or "",
        final_products,
        history,
    )

    if not response:
        response = _fallback_response(final_products)

    # Add follow-up question from situation map
    from backend.llm.prompts import SITUATION_FOLLOWUPS
    followup = SITUATION_FOLLOWUPS.get(situation.situation_key or "")
    if followup and followup not in response:
        response = response.rstrip() + f"\n\n{followup}"

    # Update memory
    memory.update_context(session_id,
        situation_key=situation.situation_key,
        situation_label=situation.situation_label,
    )
    memory.add_shown_products(session_id, [p.get("id", "") for p in final_products])

    return PipelineResult(
        session_id=session_id,
        response=response,
        intent="SITUATIONAL",
        products=final_products[:FINAL_TOP_K],
        sources_used=list(set(sources_used)),
        situation={"key": situation.situation_key, "label": situation.situation_label},
    )


# ── Main pipeline ──────────────────────────────────────────────────────────────

async def run_pipeline(message: str, session_id: str) -> PipelineResult:
    try:
        return await asyncio.wait_for(
            _pipeline_inner(message, session_id),
            timeout=PIPELINE_TIMEOUT,
        )
    except asyncio.TimeoutError:
        logger.error("Pipeline timeout | session=%s", session_id[:8])
        return PipelineResult(
            session_id=session_id,
            response="I'm taking too long. Please try again in a moment.",
            intent="TIMEOUT",
        )


async def _pipeline_inner(message: str, session_id: str) -> PipelineResult:
    global _CHITCHAT_IDX, _UNCLEAR_IDX

    # ── STAGE 1: Context Builder ───────────────────────────────────────────────
    logger.info("━" * 60)
    logger.info("PIPELINE [1] CONTEXT | session=%s", session_id[:8])
    logger.info("  msg: '%s'", message[:100])

    history = memory.get_history(session_id)
    ctx: SessionContext = memory.get_context(session_id)

    logger.info("  ctx: sit=%s budget=₹%s cat=%s brand=%s signals=%s",
                ctx.situation_key, ctx.budget_ceiling,
                ctx.preferred_category, ctx.preferred_brand,
                ctx.preference_signals)

    # Detect and store preference signals
    for sig in _detect_preference_signals(message):
        memory.add_preference_signal(session_id, sig)

    # ── STAGE 2: Intent Detection ──────────────────────────────────────────────
    intent_result: IntentResult = await asyncio.get_event_loop().run_in_executor(
        None, classify_intent, message, history
    )
    logger.info("PIPELINE [2] INTENT | %s (%.2f) %s",
                intent_result.intent, intent_result.confidence, intent_result.reason)

    # ── CHITCHAT ───────────────────────────────────────────────────────────────
    if intent_result.intent == "CHITCHAT":
        response = _CHITCHAT_RESPONSES[_CHITCHAT_IDX % len(_CHITCHAT_RESPONSES)]
        _CHITCHAT_IDX += 1
        _save_turn(session_id, message, response)
        return PipelineResult(session_id=session_id, response=response, intent="CHITCHAT")

    # ── UNCLEAR ────────────────────────────────────────────────────────────────
    if intent_result.intent == "UNCLEAR":
        response = _UNCLEAR_RESPONSES[_UNCLEAR_IDX % len(_UNCLEAR_RESPONSES)]
        _UNCLEAR_IDX += 1
        _save_turn(session_id, message, response)
        return PipelineResult(session_id=session_id, response=response,
                              intent="UNCLEAR", follow_up=response)

    # ── STAGE 3: SITUATIONAL PATH ──────────────────────────────────────────────
    if intent_result.intent == "SITUATIONAL":
        logger.info("PIPELINE [3] SITUATIONAL PATH")
        situation = await _run_situation(message, history)

        if situation.detected:
            result = await _handle_situational(message, session_id, situation, history, ctx)
            _save_turn(session_id, message, result.response)
            return result
        else:
            logger.info("PIPELINE [3] Situation not confirmed — fallback to RECOMMEND")
            intent_result.intent = "RECOMMEND"

    # ── STAGE 4: COMPARE PATH ─────────────────────────────────────────────────
    if intent_result.intent == "COMPARE":
        logger.info("PIPELINE [4] COMPARE PATH")
        response = await asyncio.get_event_loop().run_in_executor(
            None, generate_comparison, message, history
        )
        _save_turn(session_id, message, response)
        return PipelineResult(
            session_id=session_id,
            response=response,
            intent="COMPARE",
        )

    # ── STAGE 5: Information Completeness Check ────────────────────────────────
    follow_up_q = _check_completeness(message, ctx)
    if follow_up_q:
        logger.info("PIPELINE [5] COMPLETENESS | asking follow-up")
        _save_turn(session_id, message, follow_up_q)
        return PipelineResult(
            session_id=session_id,
            response=follow_up_q,
            intent=intent_result.intent,
            follow_up=follow_up_q,
        )

    # ── STAGE 6: Entity Extraction ─────────────────────────────────────────────
    extracted: ExtractedQuery = await _run_extraction(message, history)
    logger.info("PIPELINE [6] EXTRACTED | cat=%s max=₹%s kw='%s'",
                extracted.category, extracted.max_price, extracted.keywords[:40])

    # If extractor itself asks for follow-up
    if extracted.follow_up_needed and extracted.follow_up_question:
        _save_turn(session_id, message, extracted.follow_up_question)
        return PipelineResult(
            session_id=session_id,
            response=extracted.follow_up_question,
            intent=intent_result.intent,
            extracted_query=_query_to_dict(extracted),
            follow_up=extracted.follow_up_question,
        )

    # Apply follow-up overrides from session context
    extracted = _apply_followup_overrides(extracted, message, ctx)
    logger.info("PIPELINE [6] POST-OVERRIDE | cat=%s max=₹%s brand=%s",
                extracted.category, extracted.max_price, extracted.brand)

    # Write entities back to session context
    if extracted.max_price:
        memory.update_context(session_id, budget_ceiling=extracted.max_price)
    if extracted.category:
        memory.update_context(session_id, preferred_category=extracted.category)
    if extracted.brand:
        memory.update_context(session_id, preferred_brand=extracted.brand)
    if extracted.keywords:
        memory.update_context(session_id, last_keywords=extracted.keywords)

    # ── STAGE 7: Parallel Retrieval ────────────────────────────────────────────
    should_run_faiss = (
        intent_result.intent in {"RECOMMEND", "COMPARE"}
        or not extracted.has_mongo_filters()
    )
    logger.info("PIPELINE [7] RETRIEVAL | mongo=True faiss=%s", should_run_faiss)

    if should_run_faiss:
        mongo_results, faiss_results = await asyncio.gather(
            _async_mongo(extracted.category, extracted.brand,
                         extracted.min_price, extracted.max_price, extracted.min_rating),
            _async_faiss(extracted.keywords, extracted.category),
        )
    else:
        mongo_results = await _async_mongo(
            extracted.category, extracted.brand,
            extracted.min_price, extracted.max_price, extracted.min_rating,
        )
        faiss_results = []

    sources_used = []
    if mongo_results: sources_used.append("mongodb")
    if faiss_results: sources_used.append("faiss")

    # Broad FAISS fallback (category-aware)
    if not mongo_results and not faiss_results and extracted.keywords:
        faiss_results = await _async_faiss(extracted.keywords, extracted.category)
        if faiss_results:
            sources_used.append("faiss_broad")

    logger.info("PIPELINE [7] DONE | mongo=%d faiss=%d", len(mongo_results), len(faiss_results))

    # ── STAGE 8: Merge + Rank ──────────────────────────────────────────────────
    merged = merge_and_rerank(
        mongo_results=mongo_results,
        faiss_results=faiss_results,
        category=extracted.category,
        min_price=extracted.min_price,
        max_price=extracted.max_price,
        top_k=FINAL_TOP_K,
    )

    # Apply preference signal re-ranking
    current_signals = memory.get_context(session_id).preference_signals
    if "cheaper" in current_signals and merged:
        merged.sort(key=lambda p: p.get("price", 999999))
    elif "premium" in current_signals and merged:
        merged.sort(key=lambda p: -(p.get("rating", 0)))

    logger.info("PIPELINE [8] MERGED | count=%d signals=%s", len(merged), current_signals)

    # Track shown products
    memory.add_shown_products(session_id, [p.get("id", "") for p in merged])

    # ── STAGE 9: LLM Response (database-only) ──────────────────────────────────
    logger.info("PIPELINE [9] RESPONSE | intent=%s products=%d", intent_result.intent, len(merged))

    response = await asyncio.get_event_loop().run_in_executor(
        None, generate_response, message, intent_result.intent, merged, history
    )

    if not response:
        response = _fallback_response(merged)

    _save_turn(session_id, message, response)

    logger.info("PIPELINE COMPLETE | intent=%s products=%d", intent_result.intent, len(merged))
    logger.info("━" * 60)

    return PipelineResult(
        session_id=session_id,
        response=response,
        intent=intent_result.intent,
        products=merged,
        extracted_query=_query_to_dict(extracted),
        sources_used=sources_used,
    )


def _save_turn(session_id: str, user_msg: str, assistant_msg: str) -> None:
    memory.add_turn(session_id, "user",      user_msg)
    memory.add_turn(session_id, "assistant", assistant_msg)


def _query_to_dict(q: ExtractedQuery) -> dict:
    return {
        "category":   q.category,
        "brand":      q.brand,
        "min_price":  q.min_price,
        "max_price":  q.max_price,
        "use_cases":  q.use_cases,
        "keywords":   q.keywords,
        "min_rating": q.min_rating,
    }
