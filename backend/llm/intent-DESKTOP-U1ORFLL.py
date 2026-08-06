"""
backend/llm/intent.py  [v3 — Deterministic Shopping Detector]

UPGRADE: Added a comprehensive product keyword dictionary that runs BEFORE
the LLM call. Any message containing a product name, clothing item, electronic,
fitness item, or cosmetic is immediately classified as Shopping — no LLM needed.
This eliminates the General Chat misrouting of direct shopping queries.
"""

import json
import logging
import re
from dataclasses import dataclass

from backend.llm.client import chat_completion
from backend.llm.prompts import INTENT_SYSTEM, INTENT_USER

logger = logging.getLogger(__name__)

VALID_INTENTS = {"Shopping", "Comparison", "Travel/Lifestyle", "Greeting", "General Chat", "Product Search", "Bundle Request", "Recommendation"}

# ── Rule-based patterns ────────────────────────────────────────────────────────

_CHITCHAT_PATTERNS = [
    r"^(hi|hello|hey|hii|helo|good\s*(morning|evening|afternoon|night)|howdy|sup)\b",
    r"^(thanks?|thank\s*you|thx|ty)\b",
    r"^(bye|goodbye|see\s*you|cya)\b",
    r"^how\s*(are\s*you|r\s*u)\b",
    r"^(ok|okay|got\s*it|sure|alright|cool|great|nice|perfect|awesome)\s*[\.!]*$",
]

_COMPARE_PATTERNS = [
    r"\bvs\.?\b|\bversus\b",
    r"\bcompare\b",
    r"\bwhich\s+is\s+better\b",
    r"\bdifference\s+between\b",
]

_FILTER_PATTERNS = [
    r"\bunder\s+₹?\d+",
    r"\bbelow\s+₹?\d+",
    r"\bless\s+than\s+₹?\d+",
    r"\bshow\s+me\b",
    r"\bshow\b.{0,30}\b(phone|laptop|shoe|shirt|watch|earbuds|hoodie|jacket)\b",
]

# ── Situational life-event triggers ───────────────────────────────────────────
_SITUATIONAL_PATTERNS = [
    r"\bi'?m\s+going\s+to\s+(goa|beach|manali|himachal|mountains|college|office|gym|trek|wedding|europe|trip)\b",
    r"\bi\s+am\s+going\s+to\s+(goa|beach|manali|himachal|mountains|college|office|gym|trek|wedding|europe|trip)\b",
    r"\bjoining\s+(college|university|gym|office|company|startup)\b",
    r"\bstarting\s+(gym|college|job|my\s+gym|a\s+new\s+job|streaming|youtube\s+channel)\b",
    r"\bgetting\s+married\b",
    r"\bwedding\s+(shopping|prep|preparation|outfit)\b",
    r"\bgoing\s+on\s+a\s+trip\b",
    r"\bi'?m\s+(going\s+)?(travelling|trekking|hiking)\b",
    r"\bi\s+am\s+(going\s+)?(travelling|trekking|hiking)\b",
    r"\b(shifting|moving)\s+(home|house|city|abroad)\b",
    r"\b(becoming|want\s+to\s+become)\s+a\s*(content\s+creator|youtuber|developer|programmer)\b",
    r"\b(work|working)\s+from\s+home\b",
]


# ── DETERMINISTIC SHOPPING DETECTOR ───────────────────────────────────────────
# Exhaustive keyword sets covering ALL product categories in the catalog.
# Any message containing one of these words → immediately Shopping intent.
# No LLM call required. Order matters — most specific first.

_FASHION_KEYWORDS = {
    # tops
    "t-shirt", "tshirt", "shirt", "top", "blouse", "tank top", "polo",
    "hoodie", "sweatshirt", "pullover", "sweater", "jumper",
    # bottoms
    "jeans", "pants", "trousers", "shorts", "skirt", "leggings",
    "joggers", "sweatpants", "cargo pants", "cargo", "track pants", "chinos",
    # outerwear
    "jacket", "coat", "blazer", "windbreaker", "parka", "overcoat",
    "winter jacket", "rain jacket", "leather jacket", "denim jacket",
    # footwear
    "shoes", "sneakers", "boots", "sandals", "slippers", "heels", "loafers",
    "running shoes", "sports shoes", "flip flops", "chappal",
    # other fashion
    "dress", "kurta", "saree", "kurti", "lehenga", "sherwani", "suit",
    "formal wear", "ethnic wear", "swimwear", "beachwear", "lingerie",
    "underwear", "socks", "scarf", "gloves", "hat", "cap", "beanie",
}

_ELECTRONICS_KEYWORDS = {
    # mobile
    "phone", "mobile", "smartphone", "iphone", "android",
    # laptop & compute
    "laptop", "notebook", "macbook", "chromebook", "ultrabook", "pc", "computer",
    "tablet", "ipad",
    # audio
    "earbuds", "earphones", "headphones", "headset", "tws", "airpods",
    "wireless earbuds", "neckband", "speaker", "bluetooth speaker",
    # wearables
    "smartwatch", "watch", "fitness band", "fitness tracker",
    # peripherals
    "keyboard", "mouse", "monitor", "webcam", "microphone", "hard drive",
    "ssd", "usb hub", "charger", "power bank", "cable",
    # camera
    "camera", "dslr", "mirrorless", "gopro", "action camera", "lens",
}

_GAMING_KEYWORDS = {
    "gaming mouse", "gaming keyboard", "gaming headset", "gaming chair",
    "gaming monitor", "gaming laptop", "gaming pc",
    "controller", "gamepad", "joystick", "console",
    "playstation", "ps4", "ps5", "xbox", "nintendo", "switch",
    "gaming", "game", "esports",
}

_FITNESS_KEYWORDS = {
    "protein", "protein powder", "whey", "whey protein", "casein",
    "supplements", "creatine", "bcaa", "pre-workout", "mass gainer",
    "dumbbell", "barbell", "kettlebell", "weight plate", "resistance band",
    "yoga mat", "foam roller", "jump rope",
    "gym bag", "gym gloves", "gym belt",
    "gym shorts", "sports bra", "compression shorts",
    "running shoes", "training shoes",
    "protein bar", "nutrition bar",
}

_BEAUTY_KEYWORDS = {
    "sunscreen", "spf", "sunblock",
    "moisturizer", "face cream", "lotion", "day cream", "night cream",
    "face wash", "cleanser", "facewash", "gel wash",
    "serum", "vitamin c serum", "retinol", "niacinamide",
    "toner", "essence", "mist",
    "foundation", "concealer", "bb cream", "cc cream",
    "lipstick", "lip gloss", "lip liner", "lip balm",
    "mascara", "eyeliner", "eyeshadow", "blush", "bronzer", "highlighter",
    "makeup", "cosmetics",
    "shampoo", "conditioner", "hair mask", "hair serum", "hair oil",
    "body wash", "shower gel", "soap",
    "deodorant", "perfume", "cologne", "fragrance",
    "eye cream", "under eye", "sheet mask", "face mask",
    "skin care", "skincare", "beauty",
}

_ACCESSORIES_KEYWORDS = {
    "bag", "backpack", "handbag", "tote bag", "sling bag", "clutch",
    "wallet", "purse", "card holder",
    "sunglasses", "glasses", "spectacles",
    "belt", "tie", "bow tie", "cufflinks",
    "necklace", "bracelet", "ring", "earrings", "jewellery", "jewelry",
    "phone case", "phone cover", "laptop bag", "laptop sleeve",
    "umbrella", "luggage", "suitcase", "trolley bag",
}

_HOME_KITCHEN_KEYWORDS = {
    "mixer", "grinder", "juicer", "blender", "toaster", "microwave",
    "kettle", "coffee maker", "air fryer", "oven", "induction",
    "vacuum cleaner", "iron", "fan", "heater", "air purifier",
}

# Known brand names — a brand + any context word = direct shopping
_KNOWN_BRANDS = {
    # mobile
    "samsung", "apple", "oneplus", "nothing phone", "realme", "oppo", "vivo",
    "xiaomi", "redmi", "poco", "motorola", "nokia", "google pixel",
    # laptop
    "dell", "hp", "lenovo", "asus", "acer", "msi", "lg", "sony",
    "macbook", "thinkpad",
    # fashion
    "nike", "adidas", "puma", "reebok", "new balance", "under armour",
    "h&m", "zara", "levi's", "levis",
    # fitness
    "dymatize", "muscleblaze", "optimum nutrition", "myprotein", "bsn",
    # beauty
    "lakme", "maybelline", "loreal", "l'oreal", "nykaa", "mamaearth",
    "minimalist", "dot & key", "plum", "the ordinary",
    # audio
    "boat", "jbl", "sony", "bose", "sennheiser", "skullcandy", "noise",
    # gaming
    "razer", "corsair", "logitech", "steelseries", "hyperx",
}

# ── Colors — presence of color + any product word → shopping ──────────────────
_COLORS = {
    "black", "white", "red", "blue", "green", "yellow", "pink", "purple",
    "orange", "grey", "gray", "brown", "navy", "beige", "olive", "maroon",
    "cyan", "teal", "gold", "silver", "rose", "cream", "charcoal",
}

# Budget signals — "under 5000", "below 30k" etc.
_BUDGET_PATTERN = re.compile(
    r"^\s*(\d[\d,\.]*\s*(k|l|lac|lakh|thousand|crore)?|under\s*\d|above\s*\d|"
    r"\u20b9?\s*\d[\d,\.]*|budget.*\d)\s*$",
    re.IGNORECASE,
)

# Merge all product keywords into one flat set for fast lookup
_ALL_PRODUCT_KEYWORDS: set[str] = (
    _FASHION_KEYWORDS
    | _ELECTRONICS_KEYWORDS
    | _GAMING_KEYWORDS
    | _FITNESS_KEYWORDS
    | _BEAUTY_KEYWORDS
    | _ACCESSORIES_KEYWORDS
    | _HOME_KITCHEN_KEYWORDS
)

# Shopping trigger verbs / phrases
_SHOPPING_TRIGGER_PHRASES = re.compile(
    r"\b(buy|purchase|order|get me|find me|show me|looking for|need a|want a|"
    r"suggest|recommend|search for|i need|i want|give me)\b",
    re.IGNORECASE,
)


def _is_shopping_query(message: str) -> bool:
    """
    Deterministic shopping detector.

    Returns True immediately (without LLM) when the message contains:
      1. Any product keyword from the exhaustive catalog lists
      2. A known brand name
      3. Color + any product word from a broader color-product scan
      4. A shopping trigger phrase (buy, get me, show me...) + at least one noun

    This function must have zero false negatives for product queries.
    """
    m = message.lower().strip()

    # 1. Direct product keyword match (longest match first to avoid substring issues)
    for kw in sorted(_ALL_PRODUCT_KEYWORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(kw)}\b", m):
            logger.debug("Shopping detected via product keyword: '%s'", kw)
            return True

    # 2. Known brand name in message
    for brand in _KNOWN_BRANDS:
        if re.search(rf"\b{re.escape(brand)}\b", m):
            logger.debug("Shopping detected via brand: '%s'", brand)
            return True

    # 3. Color + any word that looks like a clothing/product item
    words = m.split()
    has_color = any(c in m for c in _COLORS)
    if has_color and len(words) >= 2:
        # If there's a color alongside a non-stop-word noun, it's likely a product
        stop_words = {"a", "an", "the", "is", "are", "was", "were", "i", "me", "my", "for",
                      "in", "on", "at", "by", "to", "do", "of", "and", "or", "but"}
        non_stop = [w for w in words if w not in stop_words and w not in _COLORS]
        if non_stop:
            # Multi-word messages with a color and a noun are almost certainly product queries
            logger.debug("Shopping detected via color+noun: '%s'", m)
            return True

    # 4. Shopping trigger phrase + at least 2 words total
    if _SHOPPING_TRIGGER_PHRASES.search(m) and len(words) >= 3:
        logger.debug("Shopping detected via trigger phrase: '%s'", m)
        return True

    return False


def _rule_based_intent(message: str) -> str | None:
    m = message.lower().strip()

    # Chitchat must be checked first — "hi", "thanks", etc.
    for pattern in _CHITCHAT_PATTERNS:
        if re.search(pattern, m):
            return "Greeting"

    # Comparison
    for pattern in _COMPARE_PATTERNS:
        if re.search(pattern, m):
            return "Comparison"

    # Situational life events
    for pattern in _SITUATIONAL_PATTERNS:
        if re.search(pattern, m):
            return "Travel/Lifestyle"

    # ── DETERMINISTIC SHOPPING CHECK ──────────────────────────────────────────
    # Must run BEFORE any "General Chat" return to prevent product queries from
    # leaking into conversational responses.
    if _is_shopping_query(message):
        return "Shopping"

    # Structured filter queries ("laptops under 50000", "show me phones below 20k")
    for pattern in _FILTER_PATTERNS:
        if re.search(pattern, m):
            return "Product Search"

    # Budget-only replies ("50k", "30000") → continuation of a shopping session
    if _BUDGET_PATTERN.match(m.strip()):
        return "Shopping"

    return None  # Fall through to LLM classification


@dataclass
class IntentResult:
    intent:     str
    confidence: float
    reason:     str

    @property
    def is_product_intent(self) -> bool:
        return self.intent in {"Shopping", "Comparison", "Product Search", "Bundle Request", "Recommendation"}


def classify_intent(message: str, history: list[dict] | None = None) -> IntentResult:
    history = history or []

    # Fast path: deterministic rule-based (covers 90%+ of real queries)
    fast_intent = _rule_based_intent(message)
    if fast_intent:
        logger.info("Intent (rule-based): %s — '%s'", fast_intent, message[:60])
        return IntentResult(intent=fast_intent, confidence=0.97, reason="rule-based match")

    # Slow path: LLM (only for edge cases the rules can't determine)
    user_prompt = INTENT_USER.format(message=message)
    context_turns = history[-4:]

    raw = chat_completion(
        system=INTENT_SYSTEM,
        history=context_turns,
        user_message=user_prompt,
        max_tokens=120,
        temperature=0.0,
    )

    if raw is None:
        logger.warning("Intent LLM unavailable — defaulting to Recommendation")
        return IntentResult(intent="Recommendation", confidence=0.4, reason="LLM unavailable")

    try:
        clean = re.sub(r"```[a-z]*", "", raw).replace("```", "").strip()
        data = json.loads(clean)

        intent = str(data.get("intent", "General Chat"))
        # Normalise casing just in case LLM varies output
        intent_map = {v.upper(): v for v in VALID_INTENTS}
        intent = intent_map.get(intent.upper(), "General Chat")

        # Safety net: if LLM still says General Chat but message looks like a product query,
        # override with Recommendation so it goes to the search pipeline.
        if intent == "General Chat" and _is_shopping_query(message):
            logger.info("LLM said General Chat but query looks like shopping — overriding to Recommendation")
            intent = "Recommendation"

        result = IntentResult(
            intent=intent,
            confidence=float(data.get("confidence", 0.5)),
            reason=str(data.get("reason", "")),
        )
        logger.info("Intent (LLM): %s (%.2f)", result.intent, result.confidence)
        return result

    except (json.JSONDecodeError, KeyError, ValueError) as exc:
        logger.error("Intent parse error: %s | raw: %.100s", exc, raw)
        return IntentResult(intent="Recommendation", confidence=0.3, reason="parse error fallback")


import json
import logging
import re
from dataclasses import dataclass

from backend.llm.client import chat_completion
from backend.llm.prompts import INTENT_SYSTEM, INTENT_USER

logger = logging.getLogger(__name__)

VALID_INTENTS = {"Shopping", "Comparison", "Travel/Lifestyle", "Greeting", "General Chat", "Product Search", "Bundle Request", "Recommendation"}

# ── Rule-based patterns ────────────────────────────────────────────────────────

_CHITCHAT_PATTERNS = [
    r"^(hi|hello|hey|hii|helo|good\s*(morning|evening|afternoon|night)|howdy|sup)\b",
    r"^(thanks?|thank\s*you|thx|ty)\b",
    r"^(bye|goodbye|see\s*you|cya)\b",
    r"^how\s*(are\s*you|r\s*u)\b",
    r"^(ok|okay|got\s*it|sure|alright|cool|great|nice|perfect|awesome)\s*[\.!]*$",
]

_COMPARE_PATTERNS = [
    r"\bvs\.?\b|\bversus\b",
    r"\bcompare\b",
    r"\bwhich\s+is\s+better\b",
    r"\bdifference\s+between\b",
]

_FILTER_PATTERNS = [
    r"\bunder\s+₹?\d+",
    r"\bbelow\s+₹?\d+",
    r"\bless\s+than\s+₹?\d+",
    r"\bshow\s+me\b.{0,30}\b(phone|laptop|shoe|shirt|watch)\b",
]

# NEW: Situational life-event triggers — checked before LLM
# These patterns ONLY match genuine life events, NOT product purchase queries.
# Critical: do NOT use patterns that overlap with "I want a laptop" type messages.
_SITUATIONAL_PATTERNS = [
    r"\bi'?m\s+going\s+to\s+(goa|beach|manali|himachal|mountains|college|office|gym|trek|wedding|europe|trip)\b",
    r"\bi\s+am\s+going\s+to\s+(goa|beach|manali|himachal|mountains|college|office|gym|trek|wedding|europe|trip)\b",
    r"\bjoining\s+(college|university|gym|office|company|startup)\b",
    r"\bstarting\s+(gym|college|job|my\s+gym|a\s+new\s+job|streaming|youtube\s+channel)\b",
    r"\bgetting\s+married\b",
    r"\bwedding\s+(shopping|prep|preparation|outfit)\b",
    r"\bgoing\s+on\s+a\s+trip\b",
    r"\bi'?m\s+(going\s+)?(travelling|trekking|hiking)\b",
    r"\bi\s+am\s+(going\s+)?(travelling|trekking|hiking)\b",
    r"\b(shifting|moving)\s+(home|house|city|abroad)\b",
    r"\b(becoming|want\s+to\s+become)\s+a\s*(content\s+creator|youtuber|developer|programmer)\b",
    r"\b(work|working)\s+from\s+home\b",
]


def _rule_based_intent(message: str) -> str | None:
    m = message.lower().strip()

    for pattern in _CHITCHAT_PATTERNS:
        if re.search(pattern, m):
            return "Greeting"

    for pattern in _COMPARE_PATTERNS:
        if re.search(pattern, m):
            return "Comparison"

    # NEW: Check for situational patterns BEFORE filter patterns
    for pattern in _SITUATIONAL_PATTERNS:
        if re.search(pattern, m):
            return "Travel/Lifestyle"

    for pattern in _FILTER_PATTERNS:
        if re.search(pattern, m):
            return "Product Search"

    # Short messages that look like budget/purpose slot answers must NOT be General Chat.
    # Budget answers: "1 lac", "50k", "30000", "1 lakh"
    # Purpose answers: "gaming", "coding", "work", "music", "student"
    # These are detected here to avoid an LLM call for common follow-up replies.
    _BUDGET_PATTERN = re.compile(
        r"^\s*(\d[\d,\.]*\s*(k|l|lac|lakh|thousand|crore)?|under\s*\d|above\s*\d|"
        r"\u20b9?\s*\d[\d,\.]*|budget.*\d)\s*$",
        re.IGNORECASE,
    )
    _PURPOSE_ANSWERS = {
        "gaming", "coding", "programming", "development", "video editing", "editing",
        "work", "office", "student", "college", "music", "camera", "photography",
        "design", "drawing", "art", "streaming", "youtube", "content creation",
        "business", "travel", "gym", "fitness", "outdoor", "running", "sports",
        "cargo pants", "track pants", "jeans", "hoodie", "t-shirt", "shoes", "sneakers",
        "protein", "whey", "supplements", "skincare", "sunscreen", "moisturizer",
    }
    if len(m.split()) <= 3:
        if _BUDGET_PATTERN.match(m.strip()) or any(p in m for p in _PURPOSE_ANSWERS):
            return "Shopping"  # It's a budget answer — continue the shopping flow
        if m.strip().lower() in _PURPOSE_ANSWERS:
            return "Shopping"  # It's a purpose answer — continue the shopping flow
        # Only return General Chat for truly small talk with no product keywords
        if not any(
            kw in m for kw in [
                "phone", "laptop", "shoe", "shirt", "gym", "game", "camera",
                "sunscreen", "skincare", "watch", "earphone", "headphone",
                "tablet", "monitor", "keyboard", "mouse", "bag", "perfume",
                "face wash", "moisturizer", "serum", "cream", "cleanser", 
                "toner", "spf", "clothing", "apparel", "wear", "makeup",
                "lipstick", "cosmetic"
            ]
        ):
            return "General Chat"

    return None


@dataclass
class IntentResult:
    intent:     str
    confidence: float
    reason:     str

    @property
    def is_product_intent(self) -> bool:
        return self.intent in {"Shopping", "Comparison", "Product Search", "Bundle Request", "Recommendation"}


def classify_intent(message: str, history: list[dict] | None = None) -> IntentResult:
    history = history or []

    # Fast path: rule-based
    fast_intent = _rule_based_intent(message)
    if fast_intent:
        logger.info("Intent (rule-based): %s — '%s'", fast_intent, message[:60])
        return IntentResult(intent=fast_intent, confidence=0.95, reason="rule-based match")

    # Slow path: LLM
    user_prompt = INTENT_USER.format(message=message)
    context_turns = history[-4:]

    raw = chat_completion(
        system=INTENT_SYSTEM,
        history=context_turns,
        user_message=user_prompt,
        max_tokens=120,
        temperature=0.0,
    )

    if raw is None:
        logger.warning("Intent LLM unavailable — defaulting to Recommendation")
        return IntentResult(intent="Recommendation", confidence=0.4, reason="LLM unavailable")

    try:
        clean = re.sub(r"```[a-z]*", "", raw).replace("```", "").strip()
        data = json.loads(clean)

        intent = str(data.get("intent", "General Chat"))
        # Clean intent just in case LLM uppercases
        intent_map = {v.upper(): v for v in VALID_INTENTS}
        intent = intent_map.get(intent.upper(), "General Chat")

        result = IntentResult(
            intent=intent,
            confidence=float(data.get("confidence", 0.5)),
            reason=str(data.get("reason", "")),
        )
        logger.info("Intent (LLM): %s (%.2f)", result.intent, result.confidence)
        return result

    except (json.JSONDecodeError, KeyError, ValueError) as exc:
        logger.error("Intent parse error: %s | raw: %.100s", exc, raw)
        return IntentResult(intent="Recommendation", confidence=0.3, reason="parse error fallback")
