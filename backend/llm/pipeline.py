"""
backend/llm/pipeline.py  [v12 — Named-Product Bypass + Name-First Search]

FIXES in v12:
  1. Named product bypass: If user specifies a product/brand/model directly,
     _check_completeness() is skipped entirely — no unnecessary follow-up questions.
  2. _search_mongo Step 0: Name-first search so 'Samsung S25 Ultra' finds the
     exact product before falling back to brand+category.
  3. Category-switch is now detected rule-based (instant, no LLM latency).
  4. clear_category_slots() also resets preferred_category, preferred_brand,
     last_keywords to prevent cross-session bleed.
"""

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from pymongo.errors import PyMongoError

from backend.database import get_collection
from backend.qdrant_search import is_loaded, semantic_search
from backend.llm.extractor import ExtractedQuery, extract_query
from backend.llm.intent import IntentResult, classify_intent
from backend.llm.memory import SessionContext, memory
from backend.llm.responder import (
    generate_comparison,
    generate_response,
    generate_alternative_response,
    find_product_in_db
)
from backend.llm.situation import SituationContext, detect_situation
from backend.merger import merge_and_rerank
from backend.llm.goal import detect_goal_change

logger = logging.getLogger(__name__)

FAISS_TOP_K      = 15
MONGO_LIMIT      = 20
FINAL_TOP_K      = 5
PIPELINE_TIMEOUT = 8   # increased from 5 to give Mongo/LLM real time

# ── Static responses ───────────────────────────────────────────────────────────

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

# ── Category normalization map (raw string → DB category) ─────────────────────

_CATEGORY_NORMALIZE = {
    # Laptop variants
    "laptops": "Laptop", "notebook": "Laptop", "macbook": "Laptop", "ultrabook": "Laptop",
    "chromebook": "Laptop", "pc": "Laptop", "computer": "Laptop",
    # Mobile variants
    "phone": "Mobile", "smartphone": "Mobile", "iphone": "Mobile", "android phone": "Mobile",
    "mobiles": "Mobile", "mobile phone": "Mobile", "cell phone": "Mobile",
    # Fashion variants
    "footwear": "Fashion", "shoes": "Fashion", "sneakers": "Fashion",
    "clothing": "Fashion", "clothes": "Fashion", "shirt": "Fashion", "pant": "Fashion",
    "jacket": "Fashion", "wear": "Fashion", "apparel": "Fashion", "dress": "Fashion",
    "shorts": "Fashion", "jeans": "Fashion", "t-shirt": "Fashion", "tshirt": "Fashion",
    "sandals": "Fashion", "slippers": "Fashion", "heels": "Fashion",
    "beachwear": "Fashion", "swimwear": "Fashion", "kurta": "Fashion",
    # Fitness variants
    "protein": "Fitness", "supplements": "Fitness", "gym equipment": "Fitness",
    "dumbbell": "Fitness", "whey": "Fitness", "yoga mat": "Fitness",
    "resistance band": "Fitness", "gym": "Fitness", "exercise": "Fitness",
    # Gaming variants
    "console": "Gaming", "controller": "Gaming", "gaming mouse": "Gaming",
    "gaming keyboard": "Gaming", "gaming headset": "Gaming", "playstation": "Gaming",
    "xbox": "Gaming", "nintendo": "Gaming",
    # Beauty & Skincare — CORRECTED: DB uses "Beauty & Skincare", not "Cosmetics"
    "lipstick": "Beauty & Skincare", "makeup": "Beauty & Skincare",
    "skincare": "Beauty & Skincare", "skin care": "Beauty & Skincare",
    "cosmetic": "Beauty & Skincare", "cosmetics": "Beauty & Skincare",
    "sunscreen": "Beauty & Skincare", "spf": "Beauty & Skincare",
    "moisturizer": "Beauty & Skincare", "serum": "Beauty & Skincare",
    "face wash": "Beauty & Skincare", "cleanser": "Beauty & Skincare",
    "toner": "Beauty & Skincare", "lotion": "Beauty & Skincare",
    "cream": "Beauty & Skincare", "face cream": "Beauty & Skincare",
    "foundation": "Beauty & Skincare", "concealer": "Beauty & Skincare",
    "blush": "Beauty & Skincare", "mascara": "Beauty & Skincare",
    "eyeliner": "Beauty & Skincare", "perfume": "Beauty & Skincare",
    "deodorant": "Beauty & Skincare", "body wash": "Beauty & Skincare",
    "shampoo": "Beauty & Skincare", "conditioner": "Beauty & Skincare",
    "hair care": "Beauty & Skincare", "haircare": "Beauty & Skincare",
    # Audio & Wearables
    "earphone": "Audio & Wearables", "earphones": "Audio & Wearables",
    "headphone": "Audio & Wearables", "headphones": "Audio & Wearables",
    "earbuds": "Audio & Wearables", "tws": "Audio & Wearables",
    "smartwatch": "Audio & Wearables", "watch": "Audio & Wearables",
    "speaker": "Audio & Wearables", "bluetooth speaker": "Audio & Wearables",
    # Accessories
    "bag": "Accessories", "backpack": "Accessories", "handbag": "Accessories",
    "wallet": "Accessories", "sunglasses": "Accessories", "glasses": "Accessories",
    "case": "Accessories", "cover": "Accessories",
    # Home & Kitchen
    "kitchen": "Home & Kitchen", "appliance": "Home & Kitchen",
    "mixer": "Home & Kitchen", "juicer": "Home & Kitchen",
    # Travel & Luggage
    "luggage": "Travel & Luggage", "suitcase": "Travel & Luggage",
    "travel bag": "Travel & Luggage", "trolley": "Travel & Luggage",
}

_VALID_DB_CATEGORIES = {
    "Mobile", "Laptop", "Fashion", "Fitness", "Gaming",
    "Beauty & Skincare",
    "Audio & Wearables", "Accessories", "Home & Kitchen", "Travel & Luggage",
    "Office & Stationery",
}

# ── Generic category menus (asks user to narrow down) ─────────────────────────

_GENERIC_CATEGORY_MENUS = {
    "electronics": (
        "Which electronic product are you looking for?\n\n"
        "\u2022 Mobile\n\u2022 Laptop\n\u2022 Gaming Console\n\u2022 Smartwatch\n\u2022 Earbuds"
    ),
    "fashion": (
        "Which fashion item are you looking for?\n\n"
        "\u2022 Clothing\n\u2022 Shoes\n\u2022 Accessories\n\u2022 Beachwear"
    ),
}

# Keyword-triggered clarification flows (when category is known but product type is vague)
# These trigger when the extracted category matches AND no specific product keyword is found.
_CLARIFICATION_MENUS = {
    "Beauty & Skincare": (
        "What type of skincare product are you looking for?\n\n"
        "\u2022 Sunscreen / SPF\n"
        "\u2022 Face Wash / Cleanser\n"
        "\u2022 Moisturizer / Face Cream\n"
        "\u2022 Serum\n"
        "\u2022 Foundation / Makeup\n"
        "\u2022 Complete Skincare Routine"
    ),
    "Fitness": (
        "What type of fitness product are you looking for?\n\n"
        "\u2022 Protein Supplements / Whey\n"
        "\u2022 Gym Equipment (Dumbbells, Bands)\n"
        "\u2022 Yoga Mat\n"
        "\u2022 Sports Clothing\n"
        "\u2022 Fitness Accessories"
    ),
    "Audio & Wearables": (
        "What type of audio or wearable are you looking for?\n\n"
        "\u2022 Earbuds / TWS\n"
        "\u2022 Over-Ear Headphones\n"
        "\u2022 Smartwatch\n"
        "\u2022 Bluetooth Speaker"
    ),
}

# ── Preference signals ─────────────────────────────────────────────────────────

_PREFERENCE_SIGNALS = {
    "cheaper":  ["cheaper", "less expensive", "affordable", "lower price"],
    "premium":  ["premium", "high end", "best quality", "luxury"],
    "lighter":  ["lighter", "lightweight", "portable", "easy to carry"],
    "durable":  ["durable", "long lasting", "tough", "sturdy"],
    "camera":   ["better camera", "good camera"],
    "battery":  ["better battery", "long battery"],
    "faster":   ["faster", "more powerful", "better performance"],
}

def _detect_preference_signals(message: str) -> list[str]:
    m = message.lower()
    return [sig for sig, triggers in _PREFERENCE_SIGNALS.items()
            if any(t in m for t in triggers)]

# ── Category normalization ─────────────────────────────────────────────────────

def _normalize_category(raw: Optional[str]) -> Optional[str]:
    """Map any raw extracted category to a valid DB category. Returns None if unknown."""
    if not raw:
        return None
    # Already valid
    if raw in _VALID_DB_CATEGORIES:
        return raw
    normalized = _CATEGORY_NORMALIZE.get(raw.lower())
    return normalized  # None if not in map — caller handles

# ── Slot completeness check ────────────────────────────────────────────────────

_SLOTS_REQUIRED: dict[str, dict[str, str]] = {
    "Laptop": {
        "budget":  "What's your budget for the laptop? (e.g. under ₹40k, ₹50k–₹80k, above ₹1L)",
        "purpose": "What will you mainly use it for? (Coding, Gaming, Video Editing, Student / General use)",
    },
    "Mobile": {
        "budget":  "What's your budget for the phone? (e.g. under ₹20k, ₹30k–₹50k)",
        "purpose": "What feature matters most? (Camera, Gaming, Battery life, General use)",
    },
    "Fashion": {
        "size": "What's your size? (e.g. S, M, L, XL or waist size)",
    },
    # Fitness / Gaming have no mandatory follow-up — proceed directly to search
}


# Known brand names for named-product detection
_KNOWN_BRANDS = {
    "samsung", "apple", "iphone", "oneplus", "nothing", "realme", "oppo", "vivo",
    "xiaomi", "redmi", "poco", "motorola", "nokia", "google", "pixel",
    "dell", "hp", "lenovo", "asus", "acer", "msi", "lg", "sony",
    "nike", "adidas", "puma", "reebok", "new balance", "galaxy", "macbook",
}

# Model-name signal regex: version numbers, pro/ultra/plus suffixes, etc.
_MODEL_SIGNALS = re.compile(
    r"\b(s\d{2}|note\s*\d+|ultra|pro\s*(max|plus)?|plus|max|lite|"
    r"iphone\s*\d+|galaxy\s*[a-z]\d+|pixel\s*\d+|macbook|thinkpad|pavilion|"
    r"inspiron|vivobook|zenbook|legion|ideapad|\d{2,4}[a-z]?)\b",
    re.IGNORECASE,
)


def _has_specific_product(extracted, message: str) -> bool:
    """
    Return True when the user has named a specific product/brand/model,
    so we should skip slot questions and search immediately.

    Triggers when ANY of:
      - Extractor found explicit product_names
      - Extractor found a brand AND keywords have >= 2 words
      - Message contains a known brand + model signal pattern
      - Message has a model signal with >= 2 words total
    """
    m = message.lower().strip()

    # Explicit product names extracted by LLM
    if extracted.product_names:
        return True

    # Brand + substantial keywords = user named something specific
    if extracted.brand and extracted.keywords and len(extracted.keywords.split()) >= 2:
        return True

    # Known brand in message + model signal
    has_brand = any(b in m for b in _KNOWN_BRANDS)
    has_model = bool(_MODEL_SIGNALS.search(message))
    if has_brand and has_model:
        return True

    # Model signal alone with >= 2 context words (e.g. "S25 Ultra", "iPhone 16 Pro Max")
    if has_model and len(m.split()) >= 2:
        return True

    return False


def _check_completeness(
    extracted: ExtractedQuery,
    message: str,
    ctx: SessionContext,
    session_id: str,
) -> Optional[str]:
    """Return a follow-up question string if a required slot is still missing.
    Uses static questions — no LLM call, no loop, no None risk.
    Persists the updated filled_slots to DB every evaluation.

    BYPASS: If the user named a specific product/brand/model, skip all
    slot checks and proceed directly to search immediately.
    """
    # ── BYPASS: named product detected → skip questions, search now ───────────
    if _has_specific_product(extracted, message):
        logger.info("Named product detected — bypassing slot completeness check")
        memory.update_context(session_id, shopping_active=True, current_stage="SEARCH", pending_slot=None, pending_question=None)
        return None

    cat = extracted.category or ctx.preferred_category or ""
    m = message.lower()

    slots_needed = _SLOTS_REQUIRED.get(cat, {})
    if not slots_needed:
        memory.update_context(session_id, shopping_active=True, current_stage="SEARCH", pending_slot=None, pending_question=None)
        return None  # Fashion / Fitness / Gaming: go straight to search

    # Build an up-to-date snapshot of filled slots
    filled = dict(ctx.filled_slots)

    # Budget: filled if ANY price value is available
    if extracted.max_price or extracted.min_price or ctx.budget_ceiling:
        filled["budget"] = True

    # Purpose: filled if purpose, use_case, OR known purpose keywords appear
    _PURPOSE_KEYWORDS = {
        "gaming", "coding", "camera", "battery", "editing", "video editing",
        "student", "office", "work", "programming", "design", "music",
    }
    purpose_filled = (
        bool(extracted.purpose)
        or bool(extracted.use_case)
        or bool(ctx.purpose)
        or any(kw in m for kw in _PURPOSE_KEYWORDS)
    )
    if purpose_filled:
        filled["purpose"] = True

    # Size: filled if size exists
    if extracted.size or ctx.size:
        filled["size"] = True

    # Update filled slots in memory
    memory.update_context(session_id, filled_slots=filled, shopping_active=True)

    # Also write extracted purpose/budget to session if not already there
    if extracted.purpose and not ctx.purpose:
        memory.update_context(session_id, purpose=extracted.purpose)
    if extracted.use_case and not ctx.purpose:
        memory.update_context(session_id, purpose=extracted.use_case)

    logger.info(f"Slot check | cat={cat} | filled={list(filled.keys())}")

    # Return the first missing slot question (static string, no LLM)
    for slot, question in slots_needed.items():
        if not filled.get(slot):
            logger.info(f"Missing slot: {slot} — asking static question")
            memory.update_context(session_id, pending_slot=slot, pending_question=question, current_stage="SLOT_FILLING")
            return question

    memory.update_context(session_id, pending_slot=None, pending_question=None, current_stage="SEARCH")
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

# ── DB helpers ─────────────────────────────────────────────────────────────────

async def _async_mongo(
    category: Optional[str] = None,
    brand: Optional[str] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    min_rating: Optional[float] = None,
    tags: Optional[list] = None,
    keywords: Optional[str] = None,
) -> list[dict]:
    """Single Mongo query. Supports category, brand, price range, tags, and keyword regex on name."""
    q: dict = {}
    if category:
        q["category"] = {"$regex": f"^{re.escape(category)}$", "$options": "i"}
    if brand:
        q["brand"] = {"$regex": re.escape(brand), "$options": "i"}
    if keywords:
        # Match keywords anywhere in the product name
        q["name"] = {"$regex": re.escape(keywords.strip()), "$options": "i"}

    pf: dict = {}
    if min_price is not None: pf["$gte"] = min_price
    if max_price is not None: pf["$lte"] = max_price
    if pf: q["price"] = pf
    if min_rating is not None: q["rating"] = {"$gte": min_rating}
    if tags:
        q["tags"] = {"$in": tags}

    try:
        def _sync():
            return list(get_collection().find(q, {"_id": 0}).sort("rating", -1).limit(MONGO_LIMIT))
        return await asyncio.get_event_loop().run_in_executor(None, _sync)
    except PyMongoError as exc:
        logger.error(f"MongoDB error: {exc}")
        return []


async def _search_mongo(extracted: ExtractedQuery) -> tuple[list[dict], str]:
    """
    Four-step Mongo search (most-specific → broadest):
      Step 0: Name-first search — match keywords directly in product name (catches exact model names)
      Step 1: category + brand + price filter (standard structured query)
      Step 2: Broadened — drop brand, keyword search in name
      Step 3: Category-only fallback
    Returns (docs, match_type) where match_type is 'exact', 'broadened', or 'none'
    """
    cat = extracted.category
    brand = extracted.brand
    min_p = extracted.min_price
    max_p = extracted.max_price
    min_r = extracted.min_rating
    kws = extracted.keywords.strip() if extracted.keywords else None

    # ── Step 0: Name-first search ──────────────────────────────────────────────
    # Search name/keywords directly first to catch exact model names AND single-word products.
    # e.g. "Samsung S25 Ultra", "iPhone 16 Pro Max", "MacBook Air M3", "sunscreen"
    
    # Synthesize search terms from extracted fields
    search_parts = []
    if extracted.color: search_parts.append(extracted.color)
    if extracted.brand: search_parts.append(extracted.brand)
    if extracted.product: search_parts.append(extracted.product)
    if kws: search_parts.append(kws)
    
    synthetic_kws = " ".join(search_parts).strip()
    search_term = synthetic_kws if len(synthetic_kws) > 0 else None

    if search_term and len(search_term) >= 3:  # at least 3 chars (avoids single letters)
        logger.info(f"Mongo Step 0: Name-first search | kws='{search_term}'")
        name_docs = await _async_mongo(
            category=cat,
            brand=None,
            min_price=min_p,
            max_price=max_p,
            min_rating=min_r,
            keywords=search_term,
        )
        logger.info(f"Mongo Step 0 Count: {len(name_docs)}")
        if name_docs:
            return name_docs, "exact"

    # ── Step 1: Standard query (brand + category + price) ──────────────────────
    mongo_start = time.time()
    docs = await _async_mongo(cat, brand, min_p, max_p, min_r)
    logger.info(f"Mongo Step 1 | time={time.time() - mongo_start:.3f}s | Count: {len(docs)}")

    if docs:
        return docs, "exact"

    # ── Step 2: Broadened — drop brand, keyword search in name ─────────────────
    if search_term and len(search_term) > 2:
        logger.info("Mongo Step 2: Broadening (no brand, keyword in name)")
        docs = await _async_mongo(cat, None, min_p, max_p, min_r, keywords=search_term)
        logger.info(f"Mongo Step 2 Count: {len(docs)}")
        if docs:
            return docs, "broadened"

    # ── Step 3: Category-only fallback ─────────────────────────────────────────
    if cat:
        logger.info("Mongo Step 3: Category-only fallback")
        docs = await _async_mongo(cat, None, None, max_p, None)
        logger.info(f"Mongo Step 3 Count: {len(docs)}")
        if docs:
            return docs, "broadened"

    return [], "none"


async def _search_qdrant(keywords: str, category: Optional[str] = None) -> list[dict]:
    if not is_loaded() or not keywords:
        return []
    qdrant_start = time.time()
    def _sync():
        return semantic_search(keywords=[keywords], top_k=FAISS_TOP_K, category_filter=category)
    results = await asyncio.get_event_loop().run_in_executor(None, _sync)
    logger.info(f"Qdrant Start | Qdrant End: {time.time() - qdrant_start:.3f}s | Count: {len(results)}")
    return results

# ── Async wrappers ─────────────────────────────────────────────────────────────

async def _run_extraction(message: str, history: list[dict]) -> ExtractedQuery:
    return await asyncio.get_event_loop().run_in_executor(None, extract_query, message, history)

async def _run_intent(message: str, history: list[dict]) -> IntentResult:
    return await asyncio.get_event_loop().run_in_executor(None, classify_intent, message, history)

async def _run_situation(message: str, history: list[dict]) -> SituationContext:
    return await asyncio.get_event_loop().run_in_executor(None, detect_situation, message, history)

# ── Fallback template ──────────────────────────────────────────────────────────

def _no_results_response(extracted: ExtractedQuery, ctx: SessionContext, faiss_results: list[dict]) -> str:
    """Build a graceful 'no exact match' response. Never says 'product not found'."""
    cat = extracted.category or ctx.preferred_category or "the requested category"
    if faiss_results:
        lines = [f"I couldn't find an exact match for your search in **{cat}**. Here are some similar products that might work:\n"]
        for i, p in enumerate(faiss_results[:3], 1):
            lines.append(
                f"{i}. **{p.get('name')}** by {p.get('brand')} "
                f"— ₹{p.get('price', 0):,} | ⭐{p.get('rating')}"
            )
        lines.append("\nWould you like to adjust your budget or see more options?")
        return "\n".join(lines)
    return (
        f"I searched our catalog for **{cat}** products but couldn't find matches right now. "
        "Could you adjust your budget range or try a different brand? I'm here to help!"
    )

def _apply_context_overrides(extracted: ExtractedQuery, message: str, ctx: SessionContext) -> ExtractedQuery:
    """Inherit context from session where the current message left slots empty."""
    m = message.lower().strip()

    if any(kw in m for kw in ["cheaper", "more affordable", "lower budget"]):
        if ctx.budget_ceiling: extracted.max_price = ctx.budget_ceiling * 0.75
    elif any(kw in m for kw in ["premium", "high end"]):
        if ctx.budget_ceiling: extracted.max_price = ctx.budget_ceiling * 1.5

    brand_match = re.search(r"\bonly\s+(\w+)\b", m)
    if brand_match:
        extracted.brand = brand_match.group(1).title()

    # Manual mapping for pending_slot if extractor missed it (e.g. short answers)
    if ctx.pending_slot and len(m.split()) <= 3:
        if ctx.pending_slot == "budget" and not extracted.max_price:
            # handled by extractor mostly, but fallback just in case
            pass
        elif ctx.pending_slot == "purpose" and not extracted.purpose and not extracted.use_case:
            extracted.purpose = message.strip()
        elif ctx.pending_slot == "size" and not extracted.size:
            extracted.size = message.strip().upper()

    # Inherit from session ONLY if current extraction didn't capture them
    if not extracted.max_price and ctx.budget_ceiling:
        extracted.max_price = ctx.budget_ceiling
    if not extracted.category and ctx.preferred_category:
        extracted.category = ctx.preferred_category
    if not extracted.subcategory and ctx.subcategory:
        extracted.subcategory = ctx.subcategory
    if not extracted.product and ctx.current_product:
        extracted.product = ctx.current_product
    if not extracted.purpose and ctx.purpose:
        extracted.purpose = ctx.purpose
    if not extracted.size and ctx.size:
        extracted.size = ctx.size
    if not extracted.occasion and ctx.occasion:
        extracted.occasion = ctx.occasion
    if not extracted.gender and ctx.gender:
        extracted.gender = ctx.gender
    if not extracted.keywords and ctx.last_keywords:
        extracted.keywords = ctx.last_keywords

    return extracted

# ── Main pipeline entry point ──────────────────────────────────────────────────

async def run_pipeline(message: str, session_id: str) -> PipelineResult:
    start_time = time.time()
    try:
        # LLM providers handle their own timeouts natively (15s).
        # We no longer apply a global timeout that cuts off Gemini if Groq exhausted the budget.
        result = await _pipeline_inner(message, session_id)
        logger.info(f"Total Execution Time: {time.time() - start_time:.2f}s")
        return result
    except Exception as e:
        logger.error(f"Pipeline Exception: {str(e)} | session={session_id[:8]}")
        ctx = memory.get_context(session_id)
        cat = ctx.preferred_category if ctx else None
        response = (
            f"I'm taking a moment to search for {cat} options — could you re-send your message?"
            if cat else
            "I encountered an unexpected issue. Could you re-send your request?"
        )
        return PipelineResult(session_id=session_id, response=response, intent="ERROR")


async def _pipeline_inner(message: str, session_id: str) -> PipelineResult:
    global _CHITCHAT_IDX, _UNCLEAR_IDX

    logger.info("━" * 60)
    logger.info(f"PIPELINE START | session={session_id[:8]} | msg='{message[:60]}'")

    history = memory.get_history(session_id)
    ctx: SessionContext = memory.get_context(session_id)

    for sig in _detect_preference_signals(message):
        memory.add_preference_signal(session_id, sig)

    # ── STAGE 0: Goal Detector ────────────────────────────────────────────────
    logger.info("STAGE 0: Goal Detection")
    if ctx.shopping_active and ctx.pending_slot:
        logger.info(f"Skipping Goal Detection — waiting for slot: {ctx.pending_slot}")
    else:
        goal_result = await asyncio.get_event_loop().run_in_executor(None, detect_goal_change, message, ctx.current_goal)
        logger.info(f"Goal: {goal_result.goal_type} (Changed: {goal_result.is_new_goal})")
        
        if goal_result.is_new_goal:
            logger.info(f"Goal changed from '{ctx.current_goal}' to '{goal_result.goal_type}'. Clearing old entities.")
            memory.clear_category_slots(session_id)
            memory.update_context(session_id, current_goal=goal_result.goal_type)
            ctx = memory.get_context(session_id)  # refresh context

    # ── STAGE 1: Intent + Extraction in parallel ───────────────────────────────
    logger.info("STAGE 1: Intent & Extraction (parallel)")
    task_intent  = asyncio.create_task(_run_intent(message, history))
    task_extract = asyncio.create_task(_run_extraction(message, history))

    intent_result: IntentResult = await task_intent
    logger.info(f"Intent: {intent_result.intent} | Confidence: {intent_result.confidence:.2f}")

    # ── Fast exits: CHITCHAT, COMPARE ─────────────────────────────────────────
    if intent_result.intent in ("CHITCHAT", "General Chat", "Greeting"):
        # Layer 1: Active shopping session → continue as Shopping
        if ctx.shopping_active:
            logger.info(
                f"General Chat suppressed — active shopping session: "
                f"cat={ctx.preferred_category}, pending_slot={ctx.pending_slot}. "
                "Treating as Shopping continuation."
            )
            intent_result.intent = "Shopping"
            # Do NOT cancel task_extract — we need it to process the slot answer

        # Layer 2: Message itself looks like a product query — never allow product
        # names to reach the chitchat response path even on a fresh session.
        elif intent_result.intent != "Greeting":
            from backend.llm.intent import _is_shopping_query
            if _is_shopping_query(message):
                logger.info(
                    f"Product query intercepted at General Chat gate — "
                    f"routing to Shopping: '{message[:60]}'"
                )
                intent_result.intent = "Shopping"
            else:
                response = _CHITCHAT_RESPONSES[_CHITCHAT_IDX % len(_CHITCHAT_RESPONSES)]
                _CHITCHAT_IDX += 1
                task_extract.cancel()
                _save_turn(session_id, message, response)
                return PipelineResult(session_id=session_id, response=response, intent="General Chat")

        else:
            # Pure Greeting ("hi", "thanks", etc.)
            response = _CHITCHAT_RESPONSES[_CHITCHAT_IDX % len(_CHITCHAT_RESPONSES)]
            _CHITCHAT_IDX += 1
            task_extract.cancel()
            _save_turn(session_id, message, response)
            return PipelineResult(session_id=session_id, response=response, intent="General Chat")

    if intent_result.intent in ("COMPARE", "Comparison"):
        task_extract.cancel()
        llm_start = time.time()
        response = await asyncio.get_event_loop().run_in_executor(None, generate_comparison, message, history)
        logger.info(f"LLM Compare: {time.time() - llm_start:.3f}s")

        # ── Fetch the two products so the frontend can render a comparison table ──
        from backend.llm.responder import _extract_product_names_from_query
        compare_products = []
        try:
            name_a, name_b = _extract_product_names_from_query(message)
            prod_a = await asyncio.get_event_loop().run_in_executor(None, find_product_in_db, name_a) if name_a else None
            prod_b = await asyncio.get_event_loop().run_in_executor(None, find_product_in_db, name_b) if name_b else None
            if prod_a:
                compare_products.append(prod_a)
            if prod_b and (not prod_a or prod_b.get("name") != prod_a.get("name")):
                compare_products.append(prod_b)
            logger.info(f"COMPARE products fetched: {[p.get('name') for p in compare_products]}")
        except Exception as exc:
            logger.warning(f"Could not fetch comparison products: {exc}")

        _save_turn(session_id, message, response)
        return PipelineResult(session_id=session_id, response=response, intent="COMPARE", products=compare_products)

    # ── STAGE 2: Situation Agent (Travel/Lifestyle intent) ────────────────
    if intent_result.intent in ("Travel/Lifestyle", "Bundle Request"):
        logger.info("STAGE 2: Situation Agent triggered for Bundle")
        
        # We always try to detect the situation to get the predicted needs
        task_extract.cancel()
        situation = await _run_situation(message, history)
        
        if situation.detected and situation.predicted_needs:
            logger.info(f"Generating bundle for {situation.situation_label}")
            bundle_products = []
            for n in situation.predicted_needs:
                # Get the top product for each need via FAISS
                res = await _search_faiss(n.keywords, n.category)
                if res:
                    bundle_products.append(res[0])
            
            if bundle_products:
                from backend.llm.responder import generate_situation_response
                llm_start = time.time()
                resp = await asyncio.get_event_loop().run_in_executor(
                    None, generate_situation_response, message, situation.situation_label, situation.response_context, bundle_products, history
                )
                logger.info(f"LLM Situation: {time.time() - llm_start:.3f}s")
                if not resp:
                    resp = f"Here is a custom bundle for your {situation.situation_label}!"
                
                _save_turn(session_id, message, resp)
                return PipelineResult(
                    session_id=session_id, 
                    response=resp, 
                    intent="Bundle Request", 
                    products=bundle_products,
                    sources_used=["faiss", "situation_agent"]
                )
            else:
                resp = (
                    "That sounds like a fun trip! What are you looking to shop for?\n\n"
                    "Here are some popular picks for this kind of plan:\n"
                    "\u2022 Sunscreen / SPF\n"
                    "\u2022 Sunglasses\n"
                    "\u2022 Travel Backpack\n"
                    "\u2022 Beachwear / Shorts\n"
                    "\u2022 Sandals\n"
                    "\u2022 Travel Accessories\n\n"
                    "Which one would you like recommendations for?"
                )
        else:
            # Situation detected but no specific products found — ask what they need
            resp = (
                "That sounds like a fun trip! What are you looking to shop for?\n\n"
                "Here are some popular picks for this kind of plan:\n"
                "\u2022 Sunscreen / SPF\n"
                "\u2022 Sunglasses\n"
                "\u2022 Travel Backpack\n"
                "\u2022 Beachwear / Shorts\n"
                "\u2022 Sandals\n"
                "\u2022 Travel Accessories\n\n"
                "Which one would you like recommendations for?"
            )
            
        _save_turn(session_id, message, resp)
        return PipelineResult(session_id=session_id, response=resp, intent="Travel/Lifestyle")

    # ── STAGE 3: Handle UNCLEAR ────────────────────────────────────────────────
    if intent_result.intent == "UNCLEAR":
        if ctx.shopping_active:
            # User is probably answering a follow-up question — re-classify as Shopping
            logger.info("UNCLEAR intent but shopping is active — treating as Shopping")
            intent_result.intent = "Shopping"
        else:
            task_extract.cancel()
            response = _UNCLEAR_RESPONSES[_UNCLEAR_IDX % len(_UNCLEAR_RESPONSES)]
            _UNCLEAR_IDX += 1
            _save_turn(session_id, message, response)
            return PipelineResult(session_id=session_id, response=response, intent="UNCLEAR", follow_up=response)

    # ── STAGE 4: Entity Extraction result ─────────────────────────────────────
    logger.info("STAGE 4: Processing Extraction")
    extracted: ExtractedQuery = await task_extract

    # Normalize category to a valid DB category
    raw_cat = extracted.category
    normalized_cat = _normalize_category(raw_cat)
    if raw_cat and not normalized_cat:
        # Unknown category — fold into keywords, don't restrict DB search
        logger.info(f"Unknown category '{raw_cat}' — folding into keywords")
        extracted.keywords = f"{raw_cat} {extracted.keywords}".strip()
        extracted.category = None
    else:
        extracted.category = normalized_cat

    # Generic category menu interception — ONLY for bare category words with no product detail.
    # e.g. "fashion" → show menu.  "Nike shoes" or "Blue jeans" → skip and search directly.
    if raw_cat and raw_cat.lower() in _GENERIC_CATEGORY_MENUS:
        from backend.llm.intent import _is_shopping_query
        kws_stripped = (extracted.keywords or "").strip().lower()
        # Show the menu only if the user provided NO product detail whatsoever
        is_bare_category = (
            not kws_stripped
            or kws_stripped == raw_cat.lower()
            or message.strip().lower() == raw_cat.lower()
        )
        # Also skip the menu if the deterministic detector already found a product keyword
        if is_bare_category and not _is_shopping_query(message):
            logger.info(f"Bare category '{raw_cat}' detected — returning menu")
            resp = _GENERIC_CATEGORY_MENUS[raw_cat.lower()]
            _save_turn(session_id, message, resp)
            return PipelineResult(session_id=session_id, response=resp, intent="RECOMMEND_GENERIC")
        logger.info(f"Generic category menu skipped — specific product detected in: '{message[:60]}'")

    # Clarification menu: If category is Beauty/Fitness/Audio AND no specific product keyword found
    # e.g. "skincare for oily skin" → ask which type of skincare product
    _VAGUE_PRODUCT_INDICATORS = {
        "Beauty & Skincare": {"skincare", "skin care", "beauty", "beauty products", "oily skin",
                              "dry skin", "sensitive skin", "anti aging", "glow", "routine"},
        "Fitness": {"fitness", "gym products", "workout gear", "exercise equipment"},
        "Audio & Wearables": {"audio", "wearables", "hearables"},
    }
    if extracted.category in _CLARIFICATION_MENUS and not extracted.keywords:
        vague_triggers = _VAGUE_PRODUCT_INDICATORS.get(extracted.category, set())
        msg_lower = message.lower()
        is_vague = any(trigger in msg_lower for trigger in vague_triggers)
        if is_vague:
            logger.info(f"Vague category query — returning clarification menu for {extracted.category}")
            resp = _CLARIFICATION_MENUS[extracted.category]
            # Save category to session so next turn inherits it
            memory.update_context(session_id, preferred_category=extracted.category)
            _save_turn(session_id, message, resp)
            return PipelineResult(session_id=session_id, response=resp, intent="CLARIFY")

    # ── STAGE 5: Session Memory — Category Switch Reset (rule-based, instant) ──
    # Detect category switch without waiting for goal LLM — much faster
    if extracted.category and ctx.preferred_category:
        if extracted.category.lower() != ctx.preferred_category.lower():
            logger.info(
                f"Category switch (rule-based): {ctx.preferred_category} → {extracted.category}. "
                "Clearing ALL session shopping context."
            )
            memory.clear_category_slots(session_id)  # now also clears category + brand
            ctx = memory.get_context(session_id)  # refresh

    # Inherit missing values from session context
    extracted = _apply_context_overrides(extracted, message, ctx)
    category_known = bool(extracted.category or ctx.preferred_category)

    # Persist extracted data to session BEFORE any early returns
    updates: dict = {}
    if extracted.max_price:  updates["budget_ceiling"]    = extracted.max_price
    if extracted.category:   updates["preferred_category"] = extracted.category
    if extracted.brand:      updates["preferred_brand"]    = extracted.brand
    if extracted.product:    updates["current_product"]    = extracted.product
    if extracted.purpose or extracted.use_case:
        updates["purpose"] = extracted.purpose or extracted.use_case
        
    # Synthesize keywords if missing, so FAISS/Mongo know what we're talking about next turn
    if not extracted.keywords:
        parts = []
        if extracted.color: parts.append(extracted.color)
        if extracted.brand: parts.append(extracted.brand)
        if extracted.product: parts.append(extracted.product)
        if parts:
            extracted.keywords = " ".join(parts).strip()
            
    if extracted.keywords:   updates["last_keywords"]      = extracted.keywords
    if updates:
        memory.update_context(session_id, **updates)

    ctx = memory.get_context(session_id)
    logger.info(f"Session State | cat={ctx.preferred_category} | budget={ctx.budget_ceiling} | purpose={ctx.purpose} | filled={list(ctx.filled_slots.keys())}")
    logger.info(f"Extracted | cat={extracted.category} | budget={extracted.max_price} | kws={extracted.keywords[:60]!r}")


    # ── STAGE 6: Slot Check → Follow-up Question ──────────────────────────────
    logger.info("STAGE 6: Slot Completeness Check")
    follow_up_q = _check_completeness(extracted, message, ctx, session_id)
    if follow_up_q:
        logger.info("Follow-up question generated — waiting for user input")
        _save_turn(session_id, message, follow_up_q)
        return PipelineResult(
            session_id=session_id,
            response=follow_up_q,
            intent=intent_result.intent,
            extracted_query=_query_to_dict(extracted),
            follow_up=follow_up_q,
        )

    # ── STAGE 6.5: Named Product Search ─────────────────────────────────────
    logger.info("STAGE 6.5: Named Product Search")
    named_product = None
    
    search_parts = []
    if extracted.color: search_parts.append(extracted.color)
    if extracted.brand: search_parts.append(extracted.brand)
    if extracted.product: search_parts.append(extracted.product)
    if extracted.keywords: search_parts.append(extracted.keywords)
    
    synthetic_kws = " ".join(search_parts).strip()
    kws = synthetic_kws if synthetic_kws else message
    
    # Only try named search if we have a reasonable keyword length and it's a shopping query
    if len(kws.split()) <= 6 and intent_result.intent in ("Shopping", "Product Search", "RECOMMEND", "Recommendation"):
        named_product = await asyncio.get_event_loop().run_in_executor(None, find_product_in_db, kws)
        
    mongo_results = []
    faiss_results = []
    match_type = "none"
    
    if named_product:
        logger.info(f"Named product found: {named_product.get('name')}")
        mongo_results = [named_product]
        match_type = "exact"
    else:
        # ── STAGE 7: Mongo Search ──────────────────────────────────────────────────
        logger.info(f"STAGE 7: Mongo | cat={extracted.category} | max_price={extracted.max_price}")
        mongo_results, match_type = await _search_mongo(extracted)
        logger.info(f"Mongo Count: {len(mongo_results)} | match_type={match_type}")
    
        qdrant_results = []
        # ── STAGE 8: Qdrant Search (only if Mongo returns 0) ───────────────────────
        if not mongo_results:
            logger.info("STAGE 8: Qdrant triggered (Mongo returned 0)")
            # Expand keywords with synonyms for better semantic matching
            _SEARCH_SYNONYMS = {
                "sunscreen": "sunscreen SPF sunblock UV protection",
                "moisturizer": "moisturizer face cream hydrating lotion",
                "face wash": "face wash cleanser facial cleanser",
                "serum": "serum vitamin C face serum skin serum",
                "laptop": "laptop notebook computer",
                "headphone": "headphone earphone earbuds",
                "shoe": "shoes sneakers footwear",
            }
            expanded_kws = kws
            m_lower = (kws or "").lower()
            for key, expansion in _SEARCH_SYNONYMS.items():
                if key in m_lower:
                    expanded_kws = expansion
                    logger.info(f"Keyword expanded: '{kws}' -> '{expanded_kws}'")
                    break
            qdrant_results = await _search_qdrant(expanded_kws, extracted.category)
            logger.info(f"Qdrant Count: {len(qdrant_results)}")
            if qdrant_results:
                match_type = "similar"
                
            # Alternative Finder Priority: Same Brand -> Nearest Price
            if qdrant_results and extracted.brand:
                qdrant_results.sort(key=lambda x: (
                    0 if (x.get("brand") or "").lower() == extracted.brand.lower() else 1,
                    abs(x.get("price", 0) - (extracted.max_price or 0))
                ))

    sources_used: list[str] = []
    if mongo_results:  sources_used.append("mongodb")
    if qdrant_results:  sources_used.append("qdrant")

    merged = merge_and_rerank(
        mongo_results=mongo_results,
        qdrant_results=qdrant_results,
        category=extracted.category,
        min_price=extracted.min_price,
        max_price=extracted.max_price,
        top_k=FINAL_TOP_K,
    )

    # Preference signal re-sorting
    signals = memory.get_context(session_id).preference_signals
    if "cheaper" in signals and merged:
        merged.sort(key=lambda p: p.get("price", 999999))
    elif "premium" in signals and merged:
        merged.sort(key=lambda p: -(p.get("rating", 0)))

    # Limit to top 3 to ensure Product Card Synchronization with the LLM response
    merged = merged[:3]

    memory.add_shown_products(session_id, [p.get("id", "") for p in merged])
    logger.info(f"Final Products Returned: {len(merged)}")

    # ── STAGE 9: Response Generation ──────────────────────────────────────────
    if not merged:
        logger.info("STAGE 9a: No products — Alternative Finder (FAISS only)")
        if faiss_results:
            try:
                llm_start = time.time()
                response = await asyncio.wait_for(
                    asyncio.get_event_loop().run_in_executor(
                        None, generate_alternative_response,
                        message, _query_to_dict(extracted), faiss_results[:3]
                    ),
                    timeout=3.0,
                )
                logger.info(f"LLM Alt: {time.time() - llm_start:.3f}s")
                if response:
                    sources_used.append("alternative_finder")
                    _save_turn(session_id, message, response)
                    return PipelineResult(
                        session_id=session_id,
                        response=response,
                        intent="ALTERNATIVE",
                        products=faiss_results[:3],
                        extracted_query=_query_to_dict(extracted),
                        sources_used=sources_used,
                    )
            except asyncio.TimeoutError:
                logger.error("Alternative Finder LLM timed out (3s)")

        # Last resort — graceful no-results message
        memory.update_context(session_id, not_found_count=ctx.not_found_count + 1)
        response = _no_results_response(extracted, ctx, faiss_results)
    else:
        logger.info("STAGE 9b: Recommendation Agent")
        if ctx.not_found_count > 0:
            memory.update_context(session_id, not_found_count=0)

        try:
            if match_type in ("broadened", "similar"):
                injected = (
                    f"{message}. [SYSTEM: We don't have an exact match for "
                    f"'{extracted.keywords or extracted.category}'. Present these similar "
                    f"products and explain why they're a great alternative.]"
                )
            else:
                injected = message

            llm_start = time.time()
            response = await asyncio.get_event_loop().run_in_executor(
                None, generate_response, injected, intent_result.intent, merged, history, ctx.current_goal or "None", ctx.to_dict()
            )
            logger.info(f"LLM Rec: {time.time() - llm_start:.3f}s")
        except Exception as exc:
            logger.error(f"Response generation error: {exc}")
            response = None

        if not response:
            # Template fallback (no LLM, pure product listing)
            lines = ["Here are the top matches from our catalog:\n"]
            for i, p in enumerate(merged[:3], 1):
                lines.append(
                    f"{i}. **{p.get('name')}** by {p.get('brand')} "
                    f"— ₹{p.get('price', 0):,} | ⭐{p.get('rating')}"
                )
            response = "\n".join(lines)

    _save_turn(session_id, message, response)
    logger.info("━" * 60)

    return PipelineResult(
        session_id=session_id,
        response=response,
        intent=intent_result.intent,
        products=merged,
        extracted_query=_query_to_dict(extracted),
        sources_used=sources_used,
    )

# ── Helpers ────────────────────────────────────────────────────────────────────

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
        "purpose":    q.purpose,
        "keywords":   q.keywords,
        "min_rating": q.min_rating,
    }
