"""
Query Planner — The Decision Layer
====================================
Decides WHICH sources to query, HOW to query them, and builds
optimized queries for both MongoDB and FAISS.

Three strategies:
  A. Structured First — FILTER intent with hard constraints
  B. Semantic First  — RECOMMEND with situation, no hard constraints
  C. Hybrid          — run both in parallel (most common)

Pure rule-based. Zero API calls.

NEW FILE — Add to backend/llm/query_planner.py
"""

import re
import logging
from .context import EnrichedContext

logger = logging.getLogger(__name__)


def _build_mongo_filters(ctx: EnrichedContext) -> dict:
    """Build MongoDB query filters from hard constraints and situational tags."""
    filters = {}
    hc = ctx.hard_constraints

    category = hc.get("category", "") or ctx.primary_category
    if category:
        filters["category"] = category

    if hc.get("price_max"):
        filters["price_max"] = hc["price_max"]
    if hc.get("price_min"):
        filters["price_min"] = hc["price_min"]

    if ctx.brand_preferences:
        filters["brands_include"] = ctx.brand_preferences
    if hc.get("brand_exclusion"):
        filters["brands_exclude"] = hc["brand_exclusion"]

    specs = hc.get("specs", {})
    if specs:
        filters["specs"] = specs

    # Situational tags for tag-based retrieval
    if ctx.situational_tags:
        filters["tags"] = ctx.situational_tags

    return filters


def _build_faiss_query(ctx: EnrichedContext) -> str:
    """
    Build a semantically rich FAISS query.
    NEVER search raw user text — transform it into terms that
    hit the embedding space accurately.
    """
    parts = []

    # Situation-derived needs (most important for situational queries)
    if ctx.situation and ctx.situation != "direct_request":
        if ctx.implied_needs:
            parts.extend(ctx.implied_needs[:6])
        if ctx.situational_tags:
            parts.extend(ctx.situational_tags[:4])

    # Category
    category = ctx.hard_constraints.get("category", "") or ctx.primary_category
    if category:
        parts.append(category)

    # Soft preferences
    if ctx.soft_preferences:
        parts.extend(ctx.soft_preferences[:4])

    # Occasion and persona
    if ctx.occasion: parts.append(ctx.occasion)
    if ctx.persona: parts.append(ctx.persona)
    if ctx.climate: parts.append(ctx.climate)

    # Implied categories
    if ctx.implied_categories:
        parts.extend(ctx.implied_categories[:3])

    # Extract meaningful words from raw message (strip preambles)
    msg = ctx.raw_message.lower()
    msg = re.sub(r"^(i'?m |i am |i want |i need |show me |recommend |suggest |find |search |looking for )", "", msg)
    msg = re.sub(r"^(going to |joining |starting |getting |working |becoming |planning |preparing )", "", msg)
    clean_msg = msg.strip()
    if clean_msg and len(clean_msg) > 2:
        parts.append(clean_msg)

    query = " ".join(dict.fromkeys(parts))  # Deduplicate while preserving order
    return query.strip() or ctx.raw_message


def _build_followup_queries(ctx: EnrichedContext) -> tuple[dict, str]:
    """Build queries for FOLLOWUP intent using session memory."""
    filters = {}
    ml = ctx.raw_message.lower()

    # Carry forward budget
    if ctx.budget_ceiling:
        filters["price_max"] = ctx.budget_ceiling

    # "Show cheaper" → reduce price ceiling
    if any(w in ml for w in ["cheaper", "less expensive", "budget", "affordable", "lower price"]):
        if ctx.budget_ceiling:
            filters["price_max"] = int(ctx.budget_ceiling * 0.70)
        # Signal for ranker to prioritize lower prices
        if "value-for-money" not in ctx.soft_preferences:
            ctx.soft_preferences.append("value-for-money")

    # "More expensive" / "premium"
    if any(w in ml for w in ["more expensive", "premium", "high end", "costlier", "better quality"]):
        if ctx.budget_ceiling:
            filters["price_min"] = int(ctx.budget_ceiling * 0.80)
            filters.pop("price_max", None)  # Remove ceiling for premium
        if "premium-build" not in ctx.soft_preferences:
            ctx.soft_preferences.append("premium-build")

    # "Only Dell" / "just Nike"
    brand_match = re.search(r"(?:only|just|show\s+me)\s+(\w+)", ml)
    if brand_match:
        brand = brand_match.group(1).title()
        filters["brands_include"] = [brand]

    # Category from last explored
    if ctx.categories_explored:
        filters["category"] = ctx.categories_explored[-1]

    # FAISS query
    faiss_parts = []
    if ctx.interested_products:
        faiss_parts.append(f"similar to {' '.join(str(p) for p in ctx.interested_products[:2])}")
    if ctx.categories_explored:
        faiss_parts.append(ctx.categories_explored[-1])
    if ctx.soft_preferences:
        faiss_parts.extend(ctx.soft_preferences[:3])
    faiss_query = " ".join(faiss_parts) if faiss_parts else ctx.raw_message

    return filters, faiss_query


def plan_retrieval(ctx: EnrichedContext) -> EnrichedContext:
    """
    Decide retrieval strategy and build optimized queries.
    Pure decision layer — no DB calls, no API calls.
    """

    # ── CHITCHAT — no retrieval ──
    if ctx.intent == "CHITCHAT":
        ctx.retrieval_strategy = "none"
        return ctx

    # ── COMPARE — find specific products ──
    if ctx.intent == "COMPARE":
        ctx.retrieval_strategy = "structured"
        if ctx.comparison_products:
            ctx.search_queries = ctx.comparison_products
        return ctx

    # ── FOLLOWUP — build from session memory ──
    if ctx.intent == "FOLLOWUP":
        ctx.retrieval_strategy = "hybrid"
        filters, fq = _build_followup_queries(ctx)
        ctx.mongo_filters = filters
        ctx.faiss_query = fq
        return ctx

    # ── Main decision logic ──
    has_hard = bool(ctx.hard_constraints)
    has_situation = bool(ctx.situation) and ctx.situation != "direct_request"
    has_category = bool(ctx.hard_constraints.get("category") or ctx.primary_category)

    # Strategy A: Structured First
    if has_hard and has_category and not has_situation:
        ctx.retrieval_strategy = "structured"
        ctx.mongo_filters = _build_mongo_filters(ctx)
        ctx.faiss_query = _build_faiss_query(ctx)
        logger.info("Strategy A: Structured First")

    # Strategy B: Semantic First (situational, no hard constraints)
    elif has_situation and not has_hard:
        ctx.retrieval_strategy = "semantic"
        ctx.faiss_query = _build_faiss_query(ctx)
        ctx.mongo_filters = _build_mongo_filters(ctx)
        # Multi-need queries for situational
        if ctx.implied_needs:
            ctx.search_queries = ctx.implied_needs[:10]
        logger.info("Strategy B: Semantic First")

    # Strategy C: Hybrid (default)
    else:
        ctx.retrieval_strategy = "hybrid"
        ctx.mongo_filters = _build_mongo_filters(ctx)
        ctx.faiss_query = _build_faiss_query(ctx)
        if ctx.implied_needs:
            ctx.search_queries = ctx.implied_needs[:8]
        logger.info("Strategy C: Hybrid")

    return ctx
