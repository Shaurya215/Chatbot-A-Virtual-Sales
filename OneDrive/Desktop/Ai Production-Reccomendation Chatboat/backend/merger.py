"""
backend/merger.py

Response generation (LLM-backed recommendation + comparison engine) AND
the merge/rerank logic that combines MongoDB structured-filter results
with FAISS semantic-search results before they reach the responder.

generate_comparison() — retrieves both products from MongoDB by name,
     runs structured comparison via Gemini, handles not-found gracefully.

generate_response() — explicitly instructs LLM to use only database
     products (anti-hallucination prompt addition).

merge_and_rerank() — dedupes + filters + scores combined Mongo/FAISS
     results for the recommendation pipeline.
"""

import json
import logging
import re
from typing import Optional

from backend.llm.client import chat_completion
from backend.llm.prompts import (
    COMPARISON_NOT_FOUND, COMPARISON_SYSTEM, COMPARISON_USER,
    RESPONSE_SYSTEM, RESPONSE_USER,
    SITUATION_RESPONSE_SYSTEM, SITUATION_RESPONSE_USER,
)

logger = logging.getLogger(__name__)

MAX_PRODUCTS_IN_PROMPT = 4


def _format_history(history: list[dict]) -> str:
    if not history:
        return "No previous conversation."
    lines = []
    for turn in history[-4:]:
        role = turn.get("role", "user").capitalize()
        content = turn.get("content", "")[:300]
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _format_products(products: list[dict]) -> str:
    """Compact product JSON — only fields LLM needs, no _id."""
    trimmed = []
    for p in products[:MAX_PRODUCTS_IN_PROMPT]:
        specs = p.get("specs", {})
        key_specs = {k: v for k, v in specs.items()
                     if k in {"RAM", "Storage", "Processor", "Battery", "GPU",
                               "Display", "Fabric", "Material", "Subcategory",
                               "Connectivity", "OS", "Weight"}}
        trimmed.append({
            "name":      p.get("name"),
            "brand":     p.get("brand"),
            "price":     p.get("price"),
            "rating":    p.get("rating"),
            "use_cases": p.get("use_cases", [])[:3],
            "tags":      p.get("tags", [])[:4],
            "desc":      str(p.get("description", ""))[:150],
            "specs":     key_specs,
        })
    return json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))


def _format_single_product(product: dict) -> str:
    """Full product JSON for comparison — include all specs."""
    p = dict(product)
    p.pop("_id", None)
    p.pop("similarity_score", None)
    p.pop("relevance_score", None)
    p.pop("source", None)
    return json.dumps(p, ensure_ascii=False, indent=2)


# ── Standard recommendation response ──────────────────────────────────────────

def generate_response(
    message:  str,
    intent:   str,
    products: list[dict],
    history:  list[dict] | None = None,
) -> Optional[str]:
    """
    Generate LLM recommendation response.
    Returns None if LLM unavailable — pipeline handles fallback.
    NEVER invents products — only uses what is in the products list.
    """
    history = history or []

    if not products:
        return (
            "I searched our catalog but couldn't find products matching your request. "
            "Try adjusting your budget or category — I'm here to help!"
        )

    user_prompt = RESPONSE_USER.format(
        message=message,
        intent=intent,
        history=_format_history(history),
        products=_format_products(products),
    )

    result = chat_completion(
        system=RESPONSE_SYSTEM,
        history=[],
        user_message=user_prompt,
        max_tokens=400,
        temperature=0.7,
    )

    if result is None:
        logger.warning("Response LLM unavailable — pipeline will use fallback")
        return None

    return result.strip()


# ── Situational response ───────────────────────────────────────────────────────

def generate_situation_response(
    message:           str,
    situation_label:   str,
    situation_context: str,
    products:          list[dict],
    history:           list[dict] | None = None,
) -> Optional[str]:
    """
    Generate a situation-aware response (e.g., for 'going to Goa').
    Groups products by need and explains why each fits the situation.
    """
    history = history or []

    if not products:
        return (
            f"I understand you're planning for {situation_label}! "
            "I couldn't find specific products in our catalog for this right now. "
            "Could you tell me which item you need most — clothing, electronics, or accessories?"
        )

    products_json = json.dumps(
        [{
            "name":      p.get("name"),
            "brand":     p.get("brand"),
            "category":  p.get("category"),
            "price":     p.get("price"),
            "rating":    p.get("rating"),
            "use_cases": p.get("use_cases", [])[:3],
            "tags":      p.get("tags", [])[:4],
            "specs":     {k: v for k, v in p.get("specs", {}).items()
                          if k in {"Fabric", "Material", "Battery", "Display", "Connectivity"}},
        } for p in products[:6]],
        ensure_ascii=False, separators=(",", ":")
    )

    user_prompt = SITUATION_RESPONSE_USER.format(
        situation_label=situation_label,
        message=message,
        situation_context=situation_context,
        products=products_json,
    )

    result = chat_completion(
        system=SITUATION_RESPONSE_SYSTEM,
        history=[],
        user_message=user_prompt,
        max_tokens=500,
        temperature=0.7,
    )

    return result.strip() if result else None


# ── Comparison engine ──────────────────────────────────────────────────────────

# ── Brand abbreviation / alias expansion ─────────────────────────────────────
# Maps common short-forms to likely full name fragments for DB search.
# Add more entries as your catalog grows.
_BRAND_ALIASES: dict[str, str] = {
    "s24":       "galaxy s24",
    "s25":       "galaxy s25",
    "s23":       "galaxy s23",
    "s22":       "galaxy s22",
    "note":      "galaxy note",
    "iphone":    "apple iphone",
    "macbook":   "apple macbook",
    "imac":      "apple imac",
    "ipad":      "apple ipad",
    "airpods":   "apple airpods",
    "pixel":     "google pixel",
    "oneplus":   "oneplus",
    "redmi":     "xiaomi redmi",
    "mi ":       "xiaomi mi",
    "realme":    "realme",
    "conceptd":  "acer conceptd",
    "concept d": "acer conceptd",
    "swift":     "acer swift",
    "aspire":    "acer aspire",
    "nitro":     "acer nitro",
}


def _expand_alias(name: str) -> str:
    """Expand known abbreviations/aliases before searching. Case-insensitive."""
    lower = name.lower().strip()
    for alias, expansion in _BRAND_ALIASES.items():
        if lower == alias or lower.startswith(alias + " ") or lower.endswith(" " + alias):
            return expansion
    return lower


def _token_score(query_name: str, product_name: str) -> float:
    """
    Score how well a product name matches a query string.
    Uses token overlap — no external libraries.

    Returns 0.0–1.0 where 1.0 = all query tokens found in product name.
    """
    q_tokens = set(re.sub(r"[^a-z0-9]", " ", query_name.lower()).split())
    p_tokens = set(re.sub(r"[^a-z0-9]", " ", product_name.lower()).split())

    if not q_tokens:
        return 0.0

    matched = sum(
        1 if tok in p_tokens else
        (0.8 if any(tok in pt for pt in p_tokens) else 0)
        for tok in q_tokens
    )
    return matched / len(q_tokens)


def _find_product_in_db(name: str, shown_products: list[dict] | None = None) -> Optional[dict]:
    """
    Multi-stage fuzzy product lookup. Priority order:
      1. Resolve against products already shown in this session (fastest, most accurate)
      2. Exact/substring regex match in MongoDB
      3. Token-scored candidate selection from a broad MongoDB fetch
      4. Alias-expanded retry (handles "s24" → "galaxy s24")

    Never invents data — returns None if no confident match found.
    """
    from backend.database import get_collection
    from pymongo.errors import PyMongoError

    name = name.strip()
    if not name:
        return None

    if shown_products:
        best_score, best_match = 0.0, None
        for p in shown_products:
            score = _token_score(name, p.get("name", ""))
            if score > best_score:
                best_score, best_match = score, p
        if best_score >= 0.5:
            logger.info("FUZZY | memory hit for '%s' → '%s' (score=%.2f)", name, best_match.get("name"), best_score)
            return best_match

    try:
        collection = get_collection()

        candidates = list(collection.find(
            {"name": {"$regex": re.escape(name), "$options": "i"}},
            {"_id": 0}
        ).limit(5))

        if candidates:
            best = max(candidates, key=lambda p: _token_score(name, p.get("name", "")))
            logger.info("FUZZY | substring match for '%s' → '%s'", name, best.get("name"))
            return best

        tokens = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if len(t) >= 2]
        if tokens:
            token_clauses = [
                {"name": {"$regex": re.escape(tok), "$options": "i"}}
                for tok in tokens
            ]
            candidates = list(collection.find(
                {"$or": token_clauses},
                {"_id": 0}
            ).limit(20))

            if candidates:
                scored = [(p, _token_score(name, p.get("name", ""))) for p in candidates]
                scored.sort(key=lambda x: -x[1])
                best_p, best_s = scored[0]
                if best_s >= 0.4:
                    logger.info("FUZZY | token match for '%s' → '%s' (score=%.2f)", name, best_p.get("name"), best_s)
                    return best_p

        expanded = _expand_alias(name)
        if expanded != name.lower():
            logger.info("FUZZY | trying alias expansion '%s' → '%s'", name, expanded)
            return _find_product_in_db(expanded, shown_products=None)

    except PyMongoError as exc:
        logger.error("MongoDB lookup failed for '%s': %s", name, exc)

    logger.info("FUZZY | no match found for '%s'", name)
    return None


def _extract_product_names_from_query(message: str) -> tuple[str, str]:
    """
    Extract two product names from a compare query.
    Handles: "Compare X vs Y", "X versus Y", "X vs Y", "compare X and Y"
    Returns (name_a, name_b) — best effort extraction.
    """
    cleaned = re.sub(r"^(compare|comparison|which\s+is\s+better)\s*", "", message.strip(), flags=re.IGNORECASE)

    parts = re.split(r"\s+(?:vs\.?|versus|and)\s+", cleaned, flags=re.IGNORECASE)

    if len(parts) >= 2:
        name_a = parts[0].strip().rstrip("?.,")
        name_b = parts[1].strip().rstrip("?.,")
        return name_a, name_b

    parts = cleaned.split(",", 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()

    return cleaned.strip(), ""


def generate_comparison(
    message: str,
    history: list[dict] | None = None,
    shown_products: list[dict] | None = None,
) -> str:
    """
    Full comparison pipeline:
    1. Extract product names from query
    2. Resolve against session memory first (fuzzy), then MongoDB
    3. Handle not-found gracefully
    4. Generate structured comparison via Gemini

    Returns comparison string — NEVER invents product data.
    Always database-driven.
    """
    history = history or []
    shown_products = shown_products or []

    name_a, name_b = _extract_product_names_from_query(message)
    logger.info("COMPARE | extracting: '%s' vs '%s'", name_a, name_b)

    product_a = _find_product_in_db(name_a, shown_products=shown_products) if name_a else None
    product_b = _find_product_in_db(name_b, shown_products=shown_products) if name_b else None

    logger.info("COMPARE | found_a=%s found_b=%s", bool(product_a), bool(product_b))

    if not product_a and not product_b:
        return (
            f"I searched our catalog but couldn't find **{name_a}** or **{name_b}**.\n\n"
            "These products may not be in our current inventory. "
            "Could you check the names or describe what you're looking for? "
            "I'll find the closest available alternatives."
        )

    if not product_a:
        found_name = product_b.get("name", name_b)
        return COMPARISON_NOT_FOUND.format(
            not_found=f"**{name_a}**",
            found_message=(
                f"I did find **{found_name}** in our catalog "
                f"at ₹{product_b.get('price', 'N/A'):,} ⭐{product_b.get('rating', 'N/A')}. "
                "Would you like me to recommend similar alternatives to compare it with?"
            )
        )

    if not product_b:
        found_name = product_a.get("name", name_a)
        return COMPARISON_NOT_FOUND.format(
            not_found=f"**{name_b}**",
            found_message=(
                f"I did find **{found_name}** in our catalog "
                f"at ₹{product_a.get('price', 'N/A'):,} ⭐{product_a.get('rating', 'N/A')}. "
                "Would you like me to recommend similar alternatives to compare it with?"
            )
        )

    user_prompt = COMPARISON_USER.format(
        message=message,
        product_a=_format_single_product(product_a),
        product_b=_format_single_product(product_b),
    )

    result = chat_completion(
        system=COMPARISON_SYSTEM,
        history=[],
        user_message=user_prompt,
        max_tokens=600,
        temperature=0.3,
    )

    if result is None:
        return _plain_text_comparison(product_a, product_b)

    return result.strip()


def _plain_text_comparison(a: dict, b: dict) -> str:
    """
    Fallback comparison when Gemini is unavailable.
    Built purely from database data — no invented content.
    """
    lines = [
        f"**{a.get('name')}** vs **{b.get('name')}**\n",
        f"| Feature | {a.get('brand', 'N/A')} | {b.get('brand', 'N/A')} |",
        "|---------|---------|---------|",
        f"| Price   | ₹{a.get('price', 'N/A'):,} | ₹{b.get('price', 'N/A'):,} |",
        f"| Rating  | ⭐{a.get('rating', 'N/A')} | ⭐{b.get('rating', 'N/A')} |",
    ]

    specs_a = a.get("specs", {})
    specs_b = b.get("specs", {})
    all_spec_keys = set(specs_a.keys()) | set(specs_b.keys())

    for key in sorted(all_spec_keys):
        val_a = specs_a.get(key, "N/A")
        val_b = specs_b.get(key, "N/A")
        lines.append(f"| {key} | {val_a} | {val_b} |")

    lines.append(
        f"\n💡 **Quick pick:** "
        f"{'**' + a.get('name','A') + '**' if a.get('rating',0) >= b.get('rating',0) else '**' + b.get('name','B') + '**'} "
        f"has a higher rating. For the best fit, check the specs above for your use case."
    )
    return "\n".join(lines)


# ── Merge + rerank engine ──────────────────────────────────────────────────────

def _result_key(p: dict) -> str:
    """Stable dedup key across Mongo (_id) and FAISS (id) result shapes."""
    pid = p.get("id") or p.get("_id")
    if pid is not None:
        return str(pid)
    return (p.get("name") or "").strip().lower()


def _passes_filters(
    p: dict,
    category: Optional[str],
    brand: Optional[str],
    min_price: Optional[float],
    max_price: Optional[float],
    min_rating: Optional[float],
) -> bool:
    if category and str(p.get("category", "")).lower() != category.lower():
        return False
    if brand and brand.lower() not in str(p.get("brand", "")).lower():
        return False
    price = p.get("price")
    if min_price is not None and (price is None or price < min_price):
        return False
    if max_price is not None and (price is None or price > max_price):
        return False
    rating = p.get("rating")
    if min_rating is not None and (rating is None or rating < min_rating):
        return False
    return True


def merge_and_rerank(
    mongo_results: list[dict],
    faiss_results: list[dict],
    *,
    category:   Optional[str] = None,
    brand:      Optional[str] = None,
    min_price:  Optional[float] = None,
    max_price:  Optional[float] = None,
    min_rating: Optional[float] = None,
    top_k:      int = 6,
    use_cases:  Optional[list[str]] = None,
) -> list[dict]:
    """
    Merge MongoDB structured-filter results with FAISS semantic-search
    results, deduplicate by product id/name, apply any outstanding filters,
    and rerank by a blend of:
      - source confidence (Mongo structured match vs FAISS distance)
      - use-case overlap with the query
      - product rating

    Never raises — returns [] if both inputs are empty.
    """
    use_cases = use_cases or []
    use_cases_lower = {uc.lower() for uc in use_cases if uc}

    merged: dict[str, dict] = {}

    # Mongo hits are precise structured matches — high base confidence
    for p in mongo_results or []:
        entry = dict(p)
        entry["_base_score"] = 1.0
        merged[_result_key(entry)] = entry

    # FAISS hits — closer distance = higher confidence
    for p in faiss_results or []:
        k = _result_key(p)
        dist = p.get("_faiss_distance", 1.0)
        score = 1.0 / (1.0 + max(dist, 0.0))
        if k in merged:
            merged[k]["_base_score"] = max(merged[k]["_base_score"], score)
        else:
            entry = dict(p)
            entry["_base_score"] = score
            merged[k] = entry

    candidates = [
        p for p in merged.values()
        if _passes_filters(p, category, brand, min_price, max_price, min_rating)
    ]

    def _use_case_bonus(p: dict) -> float:
        if not use_cases_lower:
            return 0.0
        product_use_cases = {str(uc).lower() for uc in p.get("use_cases", [])}
        return len(product_use_cases & use_cases_lower) * 0.5

    for p in candidates:
        rating_component = (p.get("rating") or 0) / 5.0 * 0.3
        p["_final_score"] = p["_base_score"] + _use_case_bonus(p) + rating_component

    candidates.sort(key=lambda p: -p["_final_score"])

    for p in candidates:
        p.pop("_base_score", None)
        p.pop("_final_score", None)
        p.pop("_faiss_distance", None)

    return candidates[:top_k]