"""
Constraint Enforcer + Multi-Signal Ranker
==========================================
Phase 1: Hard Filter (removes products violating constraints)
Phase 2: Soft Scoring (ranks by 6 weighted signals)
Phase 3: Diversity Check (prevents redundant results)

Pure rule-based. Zero API calls.

NEW FILE — Add to backend/llm/ranker.py
"""

import re
import math
import logging
from collections import defaultdict
from .context import EnrichedContext

logger = logging.getLogger(__name__)

# Tunable weights
WEIGHTS = {
    "semantic_similarity": 0.25,
    "situational_fit":     0.20,
    "rating_quality":      0.15,
    "budget_fit":          0.15,
    "source_confidence":   0.10,
    "popularity":          0.05,
    "diversity_bonus":     0.10,
}


def _get_price(p: dict) -> float | None:
    """Safely extract numeric price."""
    for key in ("price", "Price", "discounted_price", "actual_price", "selling_price"):
        val = p.get(key)
        if val is not None:
            if isinstance(val, (int, float)):
                return float(val)
            cleaned = re.sub(r"[₹,\s]", "", str(val))
            try:
                return float(cleaned)
            except ValueError:
                continue
    return None


def _get_field(p: dict, *keys, default=""):
    """Get first matching field from product dict."""
    for k in keys:
        if k in p and p[k]:
            return p[k]
    return default


# ─────────────────────────────────────────────────────────
# PHASE 1: HARD FILTER
# ─────────────────────────────────────────────────────────

def _enforce_hard_constraints(products: list[dict], ctx: EnrichedContext) -> list[dict]:
    """Remove every product violating hard constraints."""
    hc = ctx.hard_constraints
    if not hc and not ctx.shown_products:
        return products

    filtered = []
    for p in products:
        # Price ceiling
        price = _get_price(p)
        if hc.get("price_max") and price and price > hc["price_max"]:
            continue
        # Price floor
        if hc.get("price_min") and price and price < hc["price_min"]:
            continue
        # Category
        if hc.get("category"):
            p_cat = _get_field(p, "category", "Category").lower()
            if p_cat and p_cat != hc["category"].lower():
                continue
        # Brand exclusion
        if hc.get("brand_exclusion"):
            p_brand = _get_field(p, "brand", "Brand").lower()
            if any(b.lower() == p_brand for b in hc["brand_exclusion"]):
                continue

        # Mark if already shown
        p_id = str(p.get("_id", p.get("id", "")))
        if p_id and p_id in ctx.shown_products:
            p["_already_shown"] = True

        filtered.append(p)

    removed = len(products) - len(filtered)
    if removed:
        logger.info(f"Hard filter: {removed}/{len(products)} removed")
    return filtered


# ─────────────────────────────────────────────────────────
# PHASE 2: SCORING
# ─────────────────────────────────────────────────────────

def _score_semantic(p: dict) -> float:
    sim = p.get("_similarity", p.get("_faiss_score", p.get("similarity_score", 0.0)))
    try:
        return min(1.0, max(0.0, float(sim)))
    except (ValueError, TypeError):
        return 0.0


def _score_situational_fit(p: dict, ctx: EnrichedContext) -> float:
    """How well product tags match the detected situation."""
    if not ctx.situational_tags:
        return 0.5

    # Gather all product tags/keywords
    p_tags = set()
    for key in ("tags", "use_cases", "situations", "keywords"):
        val = p.get(key, [])
        if isinstance(val, list):
            p_tags.update(t.lower().strip() for t in val)
        elif isinstance(val, str):
            p_tags.update(t.strip().lower() for t in val.split(","))

    # Also check name + description
    name = _get_field(p, "name", "Name", "product_name").lower()
    desc = _get_field(p, "description", "Description").lower()

    sit_tags = set(t.lower() for t in ctx.situational_tags)

    tag_hits = len(p_tags & sit_tags)
    text_hits = sum(1 for t in sit_tags if t in name or t in desc)

    total = len(sit_tags) or 1
    return min(1.0, (tag_hits + text_hits * 0.5) / total)


def _score_rating(p: dict) -> float:
    rating = p.get("rating") or p.get("Rating") or p.get("ratings")
    try:
        return float(rating) / 5.0
    except (ValueError, TypeError):
        return 0.5


def _score_budget_fit(p: dict, ctx: EnrichedContext) -> float:
    """How well price matches user's budget sweet spot."""
    price = _get_price(p)
    if not price or not ctx.budget_ceiling:
        return 0.5

    if price > ctx.budget_ceiling:
        return 0.0

    ratio = price / ctx.budget_ceiling
    # Sweet spot: 60-90% of budget
    if 0.60 <= ratio <= 0.90: return 1.0
    elif ratio > 0.90: return 0.85
    elif ratio >= 0.40: return 0.70
    else: return 0.40


def _score_source(p: dict) -> float:
    source = p.get("_source", "")
    return {"both": 1.0, "mongodb": 0.8, "faiss": 0.6}.get(source, 0.5)


def _score_popularity(p: dict) -> float:
    for key in ("review_count", "num_reviews", "reviews", "ratings_count"):
        val = p.get(key)
        if val:
            try:
                return min(1.0, math.log10(max(1, int(val))) / 3.0)
            except (ValueError, TypeError):
                pass
    return 0.3


def _compute_scores(products: list[dict], ctx: EnrichedContext) -> list[dict]:
    """Compute weighted relevance score for each product."""
    for p in products:
        scores = {
            "semantic_similarity": _score_semantic(p),
            "situational_fit": _score_situational_fit(p, ctx),
            "rating_quality": _score_rating(p),
            "budget_fit": _score_budget_fit(p, ctx),
            "source_confidence": _score_source(p),
            "popularity": _score_popularity(p),
            "diversity_bonus": 0.1 if p.get("_already_shown") else 0.5,
        }

        total = sum(scores[k] * WEIGHTS[k] for k in WEIGHTS)
        p["_relevance_score"] = round(total, 4)
        p["_score_breakdown"] = scores

    products.sort(key=lambda x: x.get("_relevance_score", 0), reverse=True)
    return products


# ─────────────────────────────────────────────────────────
# PHASE 3: DIVERSITY
# ─────────────────────────────────────────────────────────

def _apply_diversity(products: list[dict], max_per_brand: int = 2, max_results: int = 10) -> list[dict]:
    """Max N per brand, mix of price tiers."""
    brand_counts: dict[str, int] = defaultdict(int)
    result = []

    for p in products:
        if len(result) >= max_results:
            break

        brand = _get_field(p, "brand", "Brand").lower() or "unknown"
        if brand_counts[brand] >= max_per_brand:
            continue

        brand_counts[brand] += 1
        result.append(p)

    return result


# ─────────────────────────────────────────────────────────
# CONSTRAINT RELAXATION (Fallback Tier 2)
# ─────────────────────────────────────────────────────────

def _relax_and_retry(products: list[dict], ctx: EnrichedContext) -> tuple[list[dict], bool]:
    """
    If hard filter removed everything, relax constraints:
    1. Expand price by 15%
    2. Remove brand filter
    3. Broaden category
    """
    relaxed = False

    # Try expanding price by 15%
    if ctx.hard_constraints.get("price_max"):
        relaxed_ctx = EnrichedContext(
            raw_message=ctx.raw_message,
            session_id=ctx.session_id,
            hard_constraints={
                **ctx.hard_constraints,
                "price_max": int(ctx.hard_constraints["price_max"] * 1.15),
            },
            situational_tags=ctx.situational_tags,
            shown_products=ctx.shown_products,
        )
        result = _enforce_hard_constraints(products, relaxed_ctx)
        if result:
            logger.info(f"Relaxed price by 15% → found {len(result)} products")
            return result, True

    # Try removing brand filter
    if ctx.brand_preferences or ctx.hard_constraints.get("brand_exclusion"):
        relaxed_ctx = EnrichedContext(
            raw_message=ctx.raw_message,
            session_id=ctx.session_id,
            hard_constraints={k: v for k, v in ctx.hard_constraints.items() if k != "brand_exclusion"},
            situational_tags=ctx.situational_tags,
            shown_products=ctx.shown_products,
        )
        result = _enforce_hard_constraints(products, relaxed_ctx)
        if result:
            logger.info(f"Relaxed brand → found {len(result)} products")
            return result, True

    # Try removing category
    if ctx.hard_constraints.get("category"):
        relaxed_ctx = EnrichedContext(
            raw_message=ctx.raw_message,
            session_id=ctx.session_id,
            hard_constraints={k: v for k, v in ctx.hard_constraints.items() if k != "category"},
            situational_tags=ctx.situational_tags,
            shown_products=ctx.shown_products,
        )
        result = _enforce_hard_constraints(products, relaxed_ctx)
        if result:
            logger.info(f"Relaxed category → found {len(result)} products")
            return result, True

    return [], False


# ─────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────

def rank_products(products: list[dict], ctx: EnrichedContext, max_results: int = 10) -> list[dict]:
    """
    Full ranking pipeline:
    1. Hard constraint enforcement
    2. Constraint relaxation if empty
    3. Multi-signal scoring
    4. Diversity check
    """
    if not products:
        return []

    # Phase 1: Hard filter
    filtered = _enforce_hard_constraints(products, ctx)

    # Phase 1b: Relaxation if empty
    if not filtered and products:
        filtered, relaxed = _relax_and_retry(products, ctx)
        if relaxed:
            ctx.fallback_used = True
            ctx.fallback_tier = 2

    if not filtered:
        return []

    # Phase 2: Score
    scored = _compute_scores(filtered, ctx)

    # Phase 3: Diversity
    final = _apply_diversity(scored, max_results=max_results)

    logger.info(f"Ranking: {len(products)} → {len(filtered)} filtered → {len(final)} final")
    return final
