"""
backend/services/slot_filler.py
==================================
Intelligent Slot Filler — determines which follow-up questions to ask.

Rules:
  1. Max TWO follow-up questions per interaction.
  2. Never repeat a question already answered (checks session filled_slots).
  3. Never ask optional questions unless retrieval quality depends on them.
  4. Skip all slot checks if user named a specific product (bypass mode).
  5. Different required slots per category.
"""
import logging
from typing import Optional

from backend.services.entity_extractor import EntityExtractionResult

logger = logging.getLogger(__name__)


# ── Required slots per category ─────────────────────────────────────────────────
# Keys are slot names. Values are (question, is_required).
# Optional slots are only asked if category search quality would improve significantly.

REQUIRED_SLOTS: dict[str, dict[str, dict]] = {
    "Laptop": {
        "budget": {
            "question": "What's your budget for the laptop? (e.g. under ₹40k, ₹50k–₹80k, above ₹1L)",
            "required": True,
        },
        "purpose": {
            "question": "What will you mainly use it for? (Coding / Gaming / Video Editing / General use)",
            "required": True,
        },
    },
    "Mobile": {
        "budget": {
            "question": "What's your budget for the phone? (e.g. under ₹20k, ₹30k–₹50k, premium above ₹80k)",
            "required": True,
        },
        "purpose": {
            "question": "What feature matters most? (Camera / Gaming / Battery life / General use)",
            "required": True,
        },
    },
    "Audio & Wearables": {
        "budget": {
            "question": "What's your budget? (e.g. under ₹2k, ₹2k–₹5k, premium above ₹10k)",
            "required": True,
        },
    },
    "Fashion": {
        # Fashion: no mandatory follow-ups — many products work without budget/purpose
    },
    "Fitness": {
        # Fitness: no mandatory follow-ups
    },
    "Gaming": {
        # Gaming: no mandatory follow-ups — user usually names the product
    },
    "Beauty & Skincare": {
        # Beauty: category sub-type is handled by clarification menus in pipeline
    },
    "Home & Kitchen": {
        "budget": {
            "question": "What's your budget for this appliance? (e.g. under ₹15k, ₹20k–₹40k)",
            "required": False,  # Optional — search works without it
        },
    },
    "Accessories": {},
    "Travel & Luggage": {},
    "Office & Stationery": {},
}

# Specific product types that bypass ALL slot questions (user has been specific enough)
BYPASS_KEYWORDS = {
    # Named model signals
    "pro", "max", "ultra", "plus", "lite", "mini",
    # Named products
    "iphone", "galaxy", "macbook", "thinkpad", "zenbook", "legion", "vivobook",
    "inspiron", "pavilion", "ideapad", "pixel",
}

BYPASS_BRANDS = {
    "samsung", "apple", "iphone", "oneplus", "nothing", "realme", "oppo", "vivo",
    "xiaomi", "redmi", "poco", "motorola", "nokia", "google",
    "dell", "hp", "lenovo", "asus", "acer", "msi", "lg", "sony",
    "nike", "adidas", "puma", "reebok", "new balance",
}


def _has_specific_product(entities: EntityExtractionResult, message: str) -> bool:
    """Return True when the user has named a specific enough product to skip slot questions."""
    m_lower = message.lower()

    # Named product list extracted by LLM/rule
    if entities.product_names:
        return True

    # Brand + purpose/features combo → specific enough
    if entities.brand and (entities.purpose or entities.features):
        return True

    # Brand + budget → specific enough to search
    if entities.brand and (entities.max_price or entities.min_price):
        return True

    # Known brand in message + a model/spec keyword
    has_known_brand = entities.brand is not None
    has_bypass_kw = any(kw in m_lower for kw in BYPASS_KEYWORDS)
    if has_known_brand and has_bypass_kw:
        return True

    # GPU or CPU specified → gaming/performance laptop, very specific
    if entities.gpu or entities.processor:
        return True

    # Camera in MP + budget → specific enough
    if entities.camera and (entities.max_price or entities.min_price):
        return True

    return False


def _is_slot_filled(slot: str, entities: EntityExtractionResult, filled_slots: dict) -> bool:
    """Check if a slot is already satisfied from entities or session filled_slots."""
    if slot in filled_slots:
        return True
    if slot == "budget":
        return entities.min_price is not None or entities.max_price is not None
    if slot == "purpose":
        return bool(entities.purpose or entities.use_case or entities.features)
    return False


class SlotFillingResult:
    def __init__(self, questions: list[str], is_complete: bool):
        self.questions   = questions          # list of follow-up question strings
        self.is_complete = is_complete        # True → proceed to retrieval
        self.follow_up   = questions[0] if questions else None  # First question to ask


def check_slots(
    entities: EntityExtractionResult,
    message: str,
    filled_slots: dict,
    session_id: str,
) -> SlotFillingResult:
    """
    Determines which slots are missing and returns at most 2 follow-up questions.

    Args:
        entities:     Current merged entity extraction result.
        message:      Current raw user message (for bypass detection).
        filled_slots: Already-answered slots from session memory.
        session_id:   For logging only.

    Returns:
        SlotFillingResult with questions and is_complete flag.
    """
    # ── BYPASS: named specific product → skip all questions ──────────────────
    if _has_specific_product(entities, message):
        logger.info(f"[SlotFiller] Specific product detected — bypassing slot checks | session={session_id[:8]}")
        return SlotFillingResult(questions=[], is_complete=True)

    # ── No category at all → can't determine required slots ──────────────────
    if not entities.category:
        logger.info(f"[SlotFiller] No category found — no slot questions | session={session_id[:8]}")
        return SlotFillingResult(questions=[], is_complete=True)

    category_slots = REQUIRED_SLOTS.get(entities.category, {})
    if not category_slots:
        # No required slots for this category
        return SlotFillingResult(questions=[], is_complete=True)

    missing = []
    for slot_name, slot_info in category_slots.items():
        if not slot_info.get("required", False):
            continue   # Skip optional slots unless explicitly needed
        if not _is_slot_filled(slot_name, entities, filled_slots):
            missing.append(slot_info["question"])

    # Cap at 2 questions max
    questions_to_ask = missing[:2]

    if questions_to_ask:
        logger.info(
            f"[SlotFiller] Missing {len(questions_to_ask)} required slot(s) | "
            f"cat={entities.category} | session={session_id[:8]}"
        )
        return SlotFillingResult(questions=questions_to_ask, is_complete=False)

    logger.info(f"[SlotFiller] All required slots filled | cat={entities.category} | session={session_id[:8]}")
    return SlotFillingResult(questions=[], is_complete=True)


def slots_to_filled_dict(entities: EntityExtractionResult) -> dict:
    """
    Convert entity extraction result → filled_slots dict for session memory.
    Used to update memory.filled_slots after extraction.
    """
    filled = {}
    if entities.max_price is not None or entities.min_price is not None:
        filled["budget"] = True
    if entities.purpose or entities.use_case or entities.features:
        filled["purpose"] = True
    if entities.brand:
        filled["brand"] = True
    if entities.color:
        filled["color"] = True
    if entities.ram:
        filled["ram"] = True
    if entities.storage:
        filled["storage"] = True
    if entities.gpu:
        filled["gpu"] = True
    if entities.processor:
        filled["processor"] = True
    if entities.gender:
        filled["gender"] = True
    return filled
