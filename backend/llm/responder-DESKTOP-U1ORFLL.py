"""
backend/llm/responder.py  [UPGRADED — v3]

NEW: generate_comparison() — retrieves both products from MongoDB by name,
     runs structured comparison via Gemini, handles not-found gracefully.

UPGRADED: generate_response() — now explicitly instructs LLM to use
     only database products (anti-hallucination prompt addition).

UNCHANGED: function signatures, imports, fallback logic.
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
    FOLLOWUP_SYSTEM, FOLLOWUP_USER,
    ALTERNATIVE_SYSTEM, ALTERNATIVE_USER,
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
    goal:     str = "None",
    memory:   dict = None,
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

    memory_str = json.dumps(memory) if memory else "None"
    user_prompt = RESPONSE_USER.format(
        message=message,
        goal=goal,
        intent=intent,
        memory=memory_str,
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

def find_product_in_db(name: str) -> Optional[dict]:
    """
    Search MongoDB for a product by name (fuzzy, case-insensitive).
    Returns the best match or None if not found.
    Uses the existing database connection — no new imports needed.
    """
    from backend.database import get_collection
    from pymongo.errors import PyMongoError

    try:
        collection = get_collection()

        # Try exact name first
        result = collection.find_one(
            {"name": {"$regex": re.escape(name), "$options": "i"}},
            {"_id": 0}
        )
        if result:
            return result

        # Try partial match on key words
        words = [w for w in name.split() if len(w) > 2]
        if words:
            pattern = ".*".join(re.escape(w) for w in words[:3])
            result = collection.find_one(
                {"name": {"$regex": pattern, "$options": "i"}},
                {"_id": 0}
            )
            return result

    except PyMongoError as exc:
        logger.error("MongoDB lookup failed for '%s': %s", name, exc)

    return None


def _extract_product_names_from_query(message: str) -> tuple[str, str]:
    """
    Extract two product names from a compare query.
    Handles: "Compare X vs Y", "X versus Y", "X vs Y", "compare X and Y"
    Returns (name_a, name_b) — best effort extraction.
    """
    # Remove leading "compare" / "comparison"
    cleaned = re.sub(r"^(compare|comparison|which\s+is\s+better)\s*", "", message.strip(), flags=re.IGNORECASE)

    # Split on vs / versus / and
    parts = re.split(r"\s+(?:vs\.?|versus|and)\s+", cleaned, flags=re.IGNORECASE)

    if len(parts) >= 2:
        name_a = parts[0].strip().rstrip("?.,")
        name_b = parts[1].strip().rstrip("?.,")
        return name_a, name_b

    # Fallback: split on comma
    parts = cleaned.split(",", 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()

    # Can't split — return full message as both (will likely not find either)
    return cleaned.strip(), ""


def generate_comparison(
    message: str,
    history: list[dict] | None = None,
) -> str:
    """
    Full comparison pipeline:
    1. Extract product names from query
    2. Look up both products in MongoDB
    3. Handle not-found gracefully
    4. Generate structured comparison via Gemini

    Returns comparison string — NEVER invents product data.
    Always database-driven.
    """
    history = history or []

    name_a, name_b = _extract_product_names_from_query(message)
    logger.info("COMPARE | extracting: '%s' vs '%s'", name_a, name_b)

    product_a = find_product_in_db(name_a) if name_a else None
    product_b = find_product_in_db(name_b) if name_b else None

    logger.info("COMPARE | found_a=%s found_b=%s", bool(product_a), bool(product_b))

    # ── Handle not-found cases ─────────────────────────────────────────────────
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

    # ── Both found — generate comparison via Gemini ────────────────────────────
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
        temperature=0.3,   # low temp for factual comparison
    )

    if result is None:
        # Fallback: plain text comparison from database data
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

    # Add specs from database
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


# ── Follow-up Question Engine (NEW) ─────────────────────────────────────────────

def generate_followup_question(
    message: str,
    context: str,
    missing_info: str,
) -> Optional[str]:
    """
    Generate a dynamic, natural follow-up question.
    """
    user_prompt = FOLLOWUP_USER.format(
        message=message,
        context=context,
        missing_info=missing_info,
    )

    result = chat_completion(
        system=FOLLOWUP_SYSTEM,
        history=[],
        user_message=user_prompt,
        max_tokens=100,
        temperature=0.4,
    )

    return result.strip() if result else None


# ── Alternative Finder Engine (NEW) ─────────────────────────────────────────────

def generate_alternative_response(
    message: str,
    extracted_details: dict,
    products: list[dict],
) -> Optional[str]:
    """
    Generate a response when the exact product is not found,
    but we found alternatives via the Alternative Finder Agent.
    """
    
    # Format missing details to pass to LLM
    if not products:
        return "I searched our catalog but couldn't find products matching your request. Try adjusting your budget or category — I'm here to help!"

    details_str = json.dumps(extracted_details, ensure_ascii=False)
    
    user_prompt = ALTERNATIVE_USER.format(
        message=message,
        extracted_details=details_str,
        products=_format_products(products),
    )

    result = chat_completion(
        system=ALTERNATIVE_SYSTEM,
        history=[],
        user_message=user_prompt,
        max_tokens=400,
        temperature=0.5,
    )

    return result.strip() if result else None
