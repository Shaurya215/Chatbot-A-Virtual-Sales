"""
backend/services/entity_extractor.py
======================================
Production-grade entity extractor.

Strategy:
  1. Deterministic regex + keyword dictionaries (instant, no LLM cost)
  2. LLM fallback only when confidence < threshold

Returns: EntityExtractionResult
"""
import re
import logging
from dataclasses import dataclass, field
from typing import Optional

from backend.services.entity_normalizer import (
    normalize_budget,
    normalize_budget_range,
    normalize_brand,
    normalize_category,
    normalize_feature,
    normalize_color,
    normalize_ram,
    normalize_storage,
    normalize_gender,
    BRAND_ALIASES,
    CATEGORY_ALIASES,
    FEATURE_ALIASES,
)

logger = logging.getLogger(__name__)

# ── Result dataclass ────────────────────────────────────────────────────────────

@dataclass
class EntityExtractionResult:
    # Core
    category:          Optional[str]   = None
    subcategory:       Optional[str]   = None
    brand:             Optional[str]   = None

    # Budget
    min_price:         Optional[float] = None
    max_price:         Optional[float] = None

    # Purpose / Use Case
    purpose:           Optional[str]   = None
    use_case:          Optional[str]   = None

    # Feature signals (list of canonical strings)
    features:          list[str]       = field(default_factory=list)

    # Specs
    color:             Optional[str]   = None
    ram:               Optional[str]   = None
    storage:           Optional[str]   = None
    processor:         Optional[str]   = None
    gpu:               Optional[str]   = None
    display_size:      Optional[str]   = None
    battery:           Optional[str]   = None
    camera:            Optional[str]   = None
    weight:            Optional[str]   = None
    operating_system:  Optional[str]   = None
    connectivity:      list[str]       = field(default_factory=list)

    # Lifestyle
    gender:            Optional[str]   = None
    age_group:         Optional[str]   = None
    size:              Optional[str]   = None
    material:          Optional[str]   = None

    # Search
    min_rating:        Optional[float] = None
    product_names:     list[str]       = field(default_factory=list)
    keywords:          str             = ""
    tags:              list[str]       = field(default_factory=list)

    # Meta
    confidence:        float           = 0.0
    extraction_source: str             = "rule"   # "rule" | "llm" | "hybrid"

    def merge_with_session(self, session: "EntityExtractionResult") -> "EntityExtractionResult":
        """
        Merge newly extracted entities with session entities.
        Current message values always win over session. Session values
        fill only empty current slots.
        """
        def _pick(current, stored):
            return current if current is not None else stored

        merged = EntityExtractionResult()

        merged.category     = _pick(self.category, session.category)
        merged.subcategory  = _pick(self.subcategory, session.subcategory)
        merged.brand        = _pick(self.brand, session.brand)
        merged.min_price    = _pick(self.min_price, session.min_price)
        merged.max_price    = _pick(self.max_price, session.max_price)
        merged.purpose      = _pick(self.purpose, session.purpose)
        merged.use_case     = _pick(self.use_case, session.use_case)
        merged.color        = _pick(self.color, session.color)
        merged.ram          = _pick(self.ram, session.ram)
        merged.storage      = _pick(self.storage, session.storage)
        merged.processor    = _pick(self.processor, session.processor)
        merged.gpu          = _pick(self.gpu, session.gpu)
        merged.display_size = _pick(self.display_size, session.display_size)
        merged.battery      = _pick(self.battery, session.battery)
        merged.camera       = _pick(self.camera, session.camera)
        merged.weight       = _pick(self.weight, session.weight)
        merged.operating_system = _pick(self.operating_system, session.operating_system)
        merged.gender       = _pick(self.gender, session.gender)
        merged.age_group    = _pick(self.age_group, session.age_group)
        merged.size         = _pick(self.size, session.size)
        merged.material     = _pick(self.material, session.material)
        merged.min_rating   = _pick(self.min_rating, session.min_rating)

        # Lists: union, current first
        merged.features      = list(dict.fromkeys(self.features + session.features))
        merged.connectivity  = list(dict.fromkeys(self.connectivity + session.connectivity))
        merged.tags          = list(dict.fromkeys(self.tags + session.tags))
        merged.product_names = list(dict.fromkeys(self.product_names + session.product_names))

        merged.keywords = self.keywords or session.keywords
        merged.confidence = max(self.confidence, session.confidence)
        merged.extraction_source = "hybrid" if session.category else self.extraction_source

        return merged

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None and v != [] and v != ""}


# ── Internal helpers ────────────────────────────────────────────────────────────

# Processor patterns
_CPU_PATTERNS = re.compile(
    r"\b(i[3579][\s\-]?\d{4,5}[a-z]*|ryzen\s*[3579][\s\-]?\d{4}\w*|"
    r"m[123]\s*(?:pro|max|ultra)?|snapdragon\s*\d+\w*|"
    r"mediatek\s*\w+|apple\s*m[123]|intel\s*\w+|amd\s*\w+)\b",
    re.IGNORECASE,
)

# GPU patterns
_GPU_PATTERNS = re.compile(
    r"\b(rtx\s*\d{4}\w*|gtx\s*\d{4}\w*|rx\s*\d{4}\w*|radeon\s*\w+|"
    r"nvidia\s*\w+|amd\s*radeon|intel\s*iris|arc\s*\w+)\b",
    re.IGNORECASE,
)

# Display size
_DISPLAY_PATTERNS = re.compile(r"\b(\d{1,2}\.?\d*)\s*(?:inch|\")\b", re.IGNORECASE)

# RAM patterns
_RAM_PATTERNS = re.compile(r"\b(\d+)\s*(?:gb|g)\s*(?:ram|memory|lpddr\w*)\b", re.IGNORECASE)

# Storage patterns
_STORAGE_PATTERNS = re.compile(
    r"\b(\d+)\s*(?:tb|t|gb|g)\s*(?:ssd|hdd|nvme|emmc|storage|storage)?\b",
    re.IGNORECASE,
)

# Battery patterns
_BATTERY_PATTERNS = re.compile(r"\b(\d{3,5})\s*(?:mah|m\.a\.h)\b", re.IGNORECASE)

# Weight patterns
_WEIGHT_PATTERNS = re.compile(r"\b(\d+\.?\d*)\s*(?:kg|g|grams?|kilograms?)\b", re.IGNORECASE)

# Camera patterns
_CAMERA_PATTERNS = re.compile(r"\b(\d+)\s*(?:mp|megapixels?)\b", re.IGNORECASE)

# Connectivity
_CONNECTIVITY_KEYWORDS = {
    "5g", "4g", "wifi", "wi-fi", "bluetooth", "nfc", "usb-c", "thunderbolt",
    "hdmi", "usb", "lte", "3g",
}

# OS patterns
_OS_MAP = {
    "windows": "Windows", "windows 11": "Windows 11", "windows 10": "Windows 10",
    "macos": "macOS", "mac os": "macOS", "linux": "Linux",
    "android": "Android", "ios": "iOS",
    "chrome os": "ChromeOS",
}

# Gender detection
_GENDER_SIGNALS = {
    "men": "Men", "man": "Men", "male": "Men", "gents": "Men", "mens": "Men",
    "for men": "Men", "for man": "Men",
    "women": "Women", "woman": "Women", "female": "Women",
    "ladies": "Women", "womens": "Women", "girls": "Women",
    "for women": "Women", "for woman": "Women",
    "unisex": "Unisex", "kids": "Kids", "children": "Kids", "boys": "Boys",
    "teen": "Teen",
}

# Age group signals
_AGE_SIGNALS = {
    "kids": "Kids", "children": "Kids", "child": "Kids",
    "teen": "Teen", "teenagers": "Teen",
    "adult": "Adult", "senior": "Senior",
    "family": "Family",
}

# Rating preference signals
_RATING_SIGNALS = {
    r"top\s*rated": 4.0, r"best\s*rated": 4.5, r"highly\s*rated": 4.0,
    r"4\.5\s*star": 4.5, r"4\s*star": 4.0, r"5\s*star": 5.0,
}

# Budget floor signals
_BUDGET_FLOOR_SIGNALS = re.compile(
    r"(?:above|over|more than|atleast|at least|starting at|min|minimum)\s*([\d,\.]+\s*(?:k|lakh|lac|l|cr)?)",
    re.IGNORECASE,
)

# Budget ceiling signals
_BUDGET_CEIL_SIGNALS = re.compile(
    r"(?:under|below|upto|up to|less than|within|max(?:imum)?|not more than|budget of|around|~|approx)\s*([\d,\.]+\s*(?:k|lakh|lac|l|cr)?)",
    re.IGNORECASE,
)


def _extract_category_deterministic(msg: str) -> tuple[Optional[str], Optional[str]]:
    """
    Returns (category, subcategory) detected from the message.
    Tries longest match first (e.g. 'gaming laptop' before 'laptop').
    """
    m_lower = msg.lower()
    # Longer phrases first to avoid partial matches
    sorted_aliases = sorted(CATEGORY_ALIASES.keys(), key=len, reverse=True)
    for alias in sorted_aliases:
        if re.search(r"\b" + re.escape(alias) + r"\b", m_lower):
            cat = CATEGORY_ALIASES[alias]
            # Subcategory hints
            subcategory = None
            if alias in ("shoes", "sneakers", "sandals", "heels", "slippers"):
                subcategory = "Footwear"
            elif alias in ("shirt", "pant", "jeans", "jacket", "t-shirt", "tshirt", "shorts", "kurta", "saree", "dress"):
                subcategory = "Clothing"
            elif alias in ("gaming laptop",):
                subcategory = "Gaming Laptop"
            elif alias in ("tv", "television"):
                subcategory = "TV"
            elif alias in ("washing machine",):
                subcategory = "Washing Machine"
            elif alias in ("refrigerator",):
                subcategory = "Refrigerator"
            elif alias in ("smartwatch", "watch"):
                subcategory = "Smartwatch"
            elif alias in ("earbuds", "tws", "earphone", "earphones"):
                subcategory = "Earbuds"
            elif alias in ("headphone", "headphones"):
                subcategory = "Headphones"
            return cat, subcategory
    return None, None


def _extract_brand_deterministic(msg: str) -> Optional[str]:
    """Scan for known brand aliases in message. Longest match first."""
    m_lower = msg.lower()
    sorted_brands = sorted(BRAND_ALIASES.keys(), key=len, reverse=True)
    for alias in sorted_brands:
        if re.search(r"\b" + re.escape(alias) + r"\b", m_lower):
            return BRAND_ALIASES[alias]
    return None


def _extract_purpose(msg: str) -> Optional[str]:
    """Scan for purpose/feature keywords in message."""
    m_lower = msg.lower()
    # Longer phrases first
    sorted_features = sorted(FEATURE_ALIASES.keys(), key=len, reverse=True)
    for alias in sorted_features:
        if alias in m_lower:
            return FEATURE_ALIASES[alias]
    return None


def _extract_gender(msg: str) -> Optional[str]:
    m_lower = msg.lower()
    sorted_sigs = sorted(_GENDER_SIGNALS.keys(), key=len, reverse=True)
    for sig in sorted_sigs:
        if re.search(r"\b" + re.escape(sig) + r"\b", m_lower):
            return _GENDER_SIGNALS[sig]
    return None


def _extract_age_group(msg: str) -> Optional[str]:
    m_lower = msg.lower()
    for sig, group in _AGE_SIGNALS.items():
        if re.search(r"\b" + re.escape(sig) + r"\b", m_lower):
            return group
    return None


def _extract_connectivity(msg: str) -> list[str]:
    m_lower = msg.lower()
    found = []
    for kw in _CONNECTIVITY_KEYWORDS:
        if re.search(r"\b" + re.escape(kw) + r"\b", m_lower):
            found.append(kw.upper())
    return found


def _extract_os(msg: str) -> Optional[str]:
    m_lower = msg.lower()
    for alias, canonical in _OS_MAP.items():
        if alias in m_lower:
            return canonical
    return None


def _extract_budget(msg: str) -> tuple[Optional[float], Optional[float]]:
    """Extract min and max price from message."""
    m_lower = msg.lower()

    # Try range first
    range_match = re.search(
        r"([\d,\.]+\s*(?:k|lakh|lac|l|cr)?)\s*(?:to|-|–)\s*([\d,\.]+\s*(?:k|lakh|lac|l|cr)?)",
        m_lower,
    )
    if range_match:
        mn = normalize_budget(range_match.group(1))
        mx = normalize_budget(range_match.group(2))
        return mn, mx

    # Try floor signals
    floor_match = _BUDGET_FLOOR_SIGNALS.search(m_lower)
    if floor_match:
        return normalize_budget(floor_match.group(1)), None

    # Try ceiling signals
    ceil_match = _BUDGET_CEIL_SIGNALS.search(m_lower)
    if ceil_match:
        return None, normalize_budget(ceil_match.group(1))

    # Bare "80k", "80000" with no qualifier → treat as max
    bare_k = re.search(r"(?<!\d)(\d+\.?\d*)\s*k\b", m_lower)
    if bare_k:
        return None, float(bare_k.group(1)) * 1000

    bare_num = re.search(r"(?<!\d)(\d{4,})\b", m_lower)
    if bare_num:
        return None, float(bare_num.group(1))

    return None, None


def _extract_rating(msg: str) -> Optional[float]:
    m_lower = msg.lower()
    for pattern, rating in _RATING_SIGNALS.items():
        if re.search(pattern, m_lower):
            return rating
    # Explicit "above 4.5"
    m = re.search(r"(?:above|over|at least|min(?:imum)?)\s*(\d\.?\d*)\s*(?:star|rating|stars)?", m_lower)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def _calc_confidence(result: EntityExtractionResult) -> float:
    """Score how complete the extraction is (0.0–1.0)."""
    score = 0.0
    if result.category:       score += 0.35
    if result.brand:          score += 0.20
    if result.max_price or result.min_price: score += 0.20
    if result.purpose:        score += 0.10
    if result.features:       score += 0.05
    if result.ram or result.storage: score += 0.05
    if result.gpu or result.processor: score += 0.05
    return min(round(score, 2), 1.0)


# ── Main deterministic extractor ───────────────────────────────────────────────

def extract_entities_deterministic(message: str) -> EntityExtractionResult:
    """
    Fast, zero-cost entity extraction using regex + dictionaries.
    Returns an EntityExtractionResult with confidence score.
    """
    result = EntityExtractionResult()
    msg = message.strip()

    # Category + subcategory
    cat, subcat = _extract_category_deterministic(msg)
    result.category    = cat
    result.subcategory = subcat

    # Brand
    result.brand = _extract_brand_deterministic(msg)

    # Budget
    result.min_price, result.max_price = _extract_budget(msg)

    # Purpose
    result.purpose = _extract_purpose(msg)

    # Features (can be multi-value)
    features = []
    for alias, canonical in FEATURE_ALIASES.items():
        if alias in msg.lower():
            if canonical not in features:
                features.append(canonical)
    result.features = features

    # RAM
    ram_m = _RAM_PATTERNS.search(msg)
    result.ram = normalize_ram(ram_m.group(0)) if ram_m else None

    # Storage
    stor_m = _STORAGE_PATTERNS.search(msg)
    result.storage = normalize_storage(stor_m.group(0)) if stor_m else None

    # GPU
    gpu_m = _GPU_PATTERNS.search(msg)
    result.gpu = gpu_m.group(0).upper() if gpu_m else None

    # Processor / CPU
    cpu_m = _CPU_PATTERNS.search(msg)
    result.processor = cpu_m.group(0) if cpu_m else None

    # Display
    disp_m = _DISPLAY_PATTERNS.search(msg)
    result.display_size = f"{disp_m.group(1)} inch" if disp_m else None

    # Battery
    bat_m = _BATTERY_PATTERNS.search(msg)
    result.battery = f"{bat_m.group(1)}mAh" if bat_m else None

    # Camera
    cam_m = _CAMERA_PATTERNS.search(msg)
    result.camera = f"{cam_m.group(1)}MP" if cam_m else None

    # Weight
    wt_m = _WEIGHT_PATTERNS.search(msg)
    result.weight = wt_m.group(0) if wt_m else None

    # OS
    result.operating_system = _extract_os(msg)

    # Connectivity
    result.connectivity = _extract_connectivity(msg)

    # Gender
    result.gender = _extract_gender(msg)

    # Age group
    result.age_group = _extract_age_group(msg)

    # Rating preference
    result.min_rating = _extract_rating(msg)

    # Build keyword string (for FAISS/Mongo)
    kw_parts = [p for p in [result.category, result.subcategory, result.brand,
                              result.purpose, " ".join(result.features)] if p]
    result.keywords = " ".join(kw_parts) or message

    # Confidence
    result.confidence = _calc_confidence(result)
    result.extraction_source = "rule"

    logger.debug(f"Deterministic extraction | conf={result.confidence} | cat={result.category} | "
                 f"brand={result.brand} | budget={result.min_price}-{result.max_price} | "
                 f"purpose={result.purpose}")
    return result


# ── LLM fallback extractor ──────────────────────────────────────────────────────

LLM_FALLBACK_THRESHOLD = 0.20  # Use LLM only when confidence < this

def extract_entities_llm(message: str, history: list[dict] = None) -> EntityExtractionResult:
    """
    LLM-based entity extraction as a fallback.
    Wraps the existing extractor.extract_query function.
    Only called when deterministic confidence is below threshold.
    """
    try:
        from backend.llm.extractor import extract_query
        legacy = extract_query(message, history or [])

        result = EntityExtractionResult(
            category=legacy.category,
            brand=legacy.brand,
            min_price=legacy.min_price,
            max_price=legacy.max_price,
            min_rating=legacy.min_rating,
            purpose=legacy.purpose,
            features=legacy.features,
            color=legacy.color,
            ram=legacy.ram,
            storage=legacy.storage,
            keywords=legacy.keywords or message,
            tags=legacy.tags,
            confidence=0.7,
            extraction_source="llm",
        )
        return result
    except Exception as e:
        logger.error(f"LLM extraction fallback failed: {e}")
        return EntityExtractionResult(keywords=message, confidence=0.0, extraction_source="rule")


# ── Public API ──────────────────────────────────────────────────────────────────

def extract_entities(
    message: str,
    history: list[dict] = None,
    session_entities: Optional[EntityExtractionResult] = None,
    use_llm_fallback: bool = True,
) -> EntityExtractionResult:
    """
    Main entry point for entity extraction.

    1. Run fast deterministic extraction.
    2. If confidence is low, run LLM fallback.
    3. Merge with session_entities (session always fills gaps).

    Args:
        message: Current user message
        history: Conversation history (for LLM context)
        session_entities: Previously extracted entities from session memory
        use_llm_fallback: Whether to call LLM for low-confidence messages

    Returns:
        EntityExtractionResult with merged, normalized entities
    """
    # Step 1: Deterministic
    result = extract_entities_deterministic(message)

    # Step 2: LLM fallback if needed
    if use_llm_fallback and result.confidence < LLM_FALLBACK_THRESHOLD:
        logger.info(f"Low confidence ({result.confidence}) — triggering LLM fallback")
        llm_result = extract_entities_llm(message, history)
        # Prefer LLM where it found something, keep rule-based where it did
        result = llm_result.merge_with_session(result)
        result.extraction_source = "hybrid"

    # Step 3: Merge with session
    if session_entities:
        result = result.merge_with_session(session_entities)

    logger.info(
        f"[EntityExtractor] source={result.extraction_source} | conf={result.confidence} | "
        f"cat={result.category} | brand={result.brand} | "
        f"budget={result.min_price}-{result.max_price} | purpose={result.purpose} | "
        f"features={result.features}"
    )
    return result


def session_to_entities(ctx) -> EntityExtractionResult:
    """
    Convert a SessionContext (from memory.py) into an EntityExtractionResult
    so it can be used as a session baseline for merging.
    """
    return EntityExtractionResult(
        category=getattr(ctx, "preferred_category", None),
        brand=getattr(ctx, "preferred_brand", None),
        max_price=getattr(ctx, "budget_ceiling", None),
        min_price=getattr(ctx, "budget_floor", None),
        purpose=getattr(ctx, "purpose", None),
        color=getattr(ctx, "color", None),
        ram=getattr(ctx, "ram", None),
        storage=getattr(ctx, "storage", None),
        keywords=getattr(ctx, "last_keywords", "") or "",
        confidence=0.0,
        extraction_source="session",
    )
