"""
Entity & Constraint Extractor
===============================
Separates:
  Hard constraints — enforced absolutely (price, brand exclusion, min specs)
  Soft preferences — influence ranking (lightweight, waterproof, premium)
  Situational tags — derived from situation detection

Rule-based for all structured data. Gemini only for COMPARE entity resolution.

MODIFIED FILE — Replace backend/llm/extractor.py
"""

import re
import json
import logging
from .context import EnrichedContext, context_summary_for_llm

logger = logging.getLogger(__name__)

# ─── Update these to match your actual MongoDB data ───
KNOWN_CATEGORIES = [
    "Laptop", "Mobile", "Tablet", "Headphone", "Earphone",
    "Camera", "Television", "Watch", "Fashion", "Fitness",
    "Gaming", "Speaker", "Monitor", "Keyboard", "Mouse",
    "Power Bank", "Charger", "Storage", "Printer", "Beauty",
    "Home", "Appliances", "Baby", "Audio & Wearables", "Office & Stationery",
    "Home & Kitchen", "Travel & Luggage", "Beauty & Skincare", "Accessories",
]

KNOWN_BRANDS = [
    "Apple", "Samsung", "Dell", "HP", "Lenovo", "Asus", "Acer",
    "Sony", "LG", "OnePlus", "Xiaomi", "Realme", "Oppo", "Vivo",
    "Nokia", "Google", "Microsoft", "JBL", "Boat", "Noise",
    "Nike", "Adidas", "Puma", "Reebok", "Skechers", "Bose",
    "Canon", "Nikon", "GoPro", "Logitech", "Razer", "HyperX",
    "Nothing", "iQOO", "Poco", "Redmi", "Motorola",
    "Titan", "Fossil", "Casio", "Fire-Boltt", "boAt",
    "Tefal", "L'Oréal", "Vip", "Hawkins", "Caprese", "American Tourister", 
    "Staedtler", "Nasher Miles", "Nilkamal", "Safari", "Minimalist", 
    "Peter England", "Neutrogena", "Hidesign", "Lavie", 
    "Pigeon", "Bajaj", "Borosil", "Maybelline", "Dot & Key", 
    "Kokuyo Camlin", "Uppercase", "Fastrack", "Cetaphil", 
    "Philips", "Dailyobjects", "Prestige", "Eureka Forbes", "Wildcraft", 
    "Police", "Samsonite", "The Ordinary", "Milton", "Skybags", "Classmate", 
    "Wonderchef", "Lakmé", "Plum"
]

CATEGORY_ALIASES = {
    "laptop": "Laptop", "laptops": "Laptop", "notebook": "Laptop",
    "phone": "Mobile", "mobile": "Mobile", "smartphone": "Mobile", "cellphone": "Mobile",
    "tablet": "Tablet", "ipad": "Tablet",
    "headphone": "Headphone", "headphones": "Headphone", "headset": "Headphone",
    "earphone": "Earphone", "earphones": "Earphone", "earbuds": "Earphone",
    "earbud": "Earphone", "tws": "Earphone", "airpods": "Earphone",
    "camera": "Camera", "dslr": "Camera", "mirrorless": "Camera",
    "tv": "Television", "television": "Television",
    "watch": "Watch", "smartwatch": "Watch",
    "shoes": "Fitness", "sneakers": "Fitness", "running shoes": "Fitness",
    "gym shoes": "Fitness", "sports shoes": "Fitness",
    "speaker": "Speaker", "speakers": "Speaker", "bluetooth speaker": "Speaker",
    "monitor": "Monitor", "display": "Monitor",
    "keyboard": "Keyboard", "mechanical keyboard": "Keyboard",
    "mouse": "Mouse", "gaming mouse": "Mouse",
    "power bank": "Power Bank", "powerbank": "Power Bank",
    "charger": "Charger", "fast charger": "Charger",
    "backpack": "Fashion", "bag": "Fashion", "luggage": "Fashion",
    "sunglasses": "Fashion", "wallet": "Fashion",
}

PREFERENCE_MAP = {
    "lightweight": "lightweight", "light": "lightweight", "portable": "portable",
    "fast": "high-performance", "powerful": "high-performance", "performance": "high-performance",
    "good camera": "camera-quality", "camera quality": "camera-quality",
    "battery": "long-battery", "battery life": "long-battery", "long battery": "long-battery",
    "build quality": "premium-build", "premium": "premium-build", "quality": "premium-build",
    "value for money": "value-for-money", "value": "value-for-money", "affordable": "value-for-money", "budget": "value-for-money",
    "professional": "professional", "business": "professional",
    "stylish": "stylish", "design": "stylish", "good looking": "stylish", "aesthetic": "stylish",
    "durable": "durable", "rugged": "durable", "tough": "durable", "sturdy": "durable",
    "quiet": "quiet", "silent": "quiet",
    "noise cancelling": "noise-cancelling", "anc": "noise-cancelling", "noise cancellation": "noise-cancelling",
    "wireless": "wireless", "bluetooth": "wireless",
    "waterproof": "waterproof", "water resistant": "waterproof", "splash proof": "waterproof",
    "compact": "compact", "small": "compact", "mini": "compact",
    "gaming": "gaming", "rgb": "gaming",
    "comfortable": "comfortable", "ergonomic": "ergonomic",
    "bass": "bass-heavy", "bass heavy": "bass-heavy", "deep bass": "bass-heavy",
    "thin": "slim", "slim": "slim", "ultrabook": "slim",
}


# ─────────────────────────────────────────────────────────
# RULE-BASED EXTRACTION
# ─────────────────────────────────────────────────────────

def _extract_price(text: str) -> dict:
    """Extract price constraints."""
    constraints = {}
    t = text.lower().replace(",", "").replace("₹", "").replace("rs", "").replace("inr", "")

    # "under/below/less than/within/upto/budget 80000"
    m = re.search(r"(?:under|below|less\s+than|within|upto|up\s*to|max|budget|price)\s*(\d+)\s*(k|lakh)?", t)
    if m:
        price = int(m.group(1))
        if m.group(2) == "k": price *= 1000
        elif m.group(2) == "lakh": price *= 100000
        constraints["price_max"] = price

    # "above/over/more than/at least/min 50000"
    m = re.search(r"(?:above|over|more\s+than|at\s+least|min|minimum|starting)\s*(\d+)\s*(k|lakh)?", t)
    if m:
        price = int(m.group(1))
        if m.group(2) == "k": price *= 1000
        elif m.group(2) == "lakh": price *= 100000
        constraints["price_min"] = price

    # "between 30000 and 50000"
    m = re.search(r"between\s*(\d+)\s*(k|lakh)?\s*(?:and|to|-)\s*(\d+)\s*(k|lakh)?", t)
    if m:
        lo = int(m.group(1))
        hi = int(m.group(3))
        if m.group(2) == "k": lo *= 1000
        elif m.group(2) == "lakh": lo *= 100000
        if m.group(4) == "k": hi *= 1000
        elif m.group(4) == "lakh": hi *= 100000
        constraints["price_min"] = lo
        constraints["price_max"] = hi

    # "30k to 50k" without "between"
    if not constraints:
        m = re.search(r"(\d+)\s*(k|lakh)?\s*(?:to|-)\s*(\d+)\s*(k|lakh)", t)
        if m:
            lo = int(m.group(1))
            hi = int(m.group(3))
            if m.group(2) == "k": lo *= 1000
            elif m.group(2) == "lakh": lo *= 100000
            if m.group(4) == "k": hi *= 1000
            elif m.group(4) == "lakh": hi *= 100000
            constraints["price_min"] = lo
            constraints["price_max"] = hi

    return constraints


def _extract_brand(text: str) -> tuple[list, list]:
    """Extract brand preferences and exclusions."""
    prefs, excls = [], []
    tl = text.lower()

    for brand in KNOWN_BRANDS:
        bl = brand.lower()
        if bl in tl:
            # Check exclusion patterns
            excl_pattern = rf"(?:not|no|except|without|don'?t\s+(?:want|like|show)|avoid|other\s+than)\s+{re.escape(bl)}"
            if re.search(excl_pattern, tl):
                excls.append(brand)
            else:
                prefs.append(brand)

    return prefs, excls


def _extract_category(text: str) -> str:
    """Extract product category."""
    tl = text.lower()
    # Check multi-word aliases first (more specific)
    for alias in sorted(CATEGORY_ALIASES.keys(), key=len, reverse=True):
        if alias in tl:
            return CATEGORY_ALIASES[alias]
    return ""


def _extract_specs(text: str) -> dict:
    """Extract technical specs as hard constraints."""
    specs = {}
    tl = text.lower()

    m = re.search(r"(\d+)\s*gb\s*ram", tl)
    if m: specs["ram_min_gb"] = int(m.group(1))

    m = re.search(r"(\d+)\s*(?:gb|tb)\s*(?:storage|ssd|hdd|rom)", tl)
    if m: specs["storage"] = m.group(0).strip()

    m = re.search(r"(\d+(?:\.\d+)?)\s*inch", tl)
    if m: specs["screen_size"] = float(m.group(1))

    m = re.search(r"(\d{4,5})\s*mah", tl)
    if m: specs["battery_mah"] = int(m.group(1))

    m = re.search(r"(\d+)\s*mp\s*(?:camera)?", tl)
    if m: specs["camera_mp"] = int(m.group(1))

    m = re.search(r"(\d+)\s*hz", tl)
    if m: specs["refresh_rate"] = int(m.group(1))

    return specs


def _extract_soft_preferences(text: str) -> list[str]:
    """Extract soft preferences."""
    prefs = []
    tl = text.lower()
    for keyword, pref in PREFERENCE_MAP.items():
        if keyword in tl and pref not in prefs:
            prefs.append(pref)
    return prefs


# ─────────────────────────────────────────────────────────
# GEMINI — only for COMPARE entity resolution
# ─────────────────────────────────────────────────────────

COMPARE_PROMPT = """Extract the exact product names being compared from this message.

MESSAGE: "{message}"

Respond with ONLY valid JSON:
{{"products": ["Product Name 1", "Product Name 2"]}}"""


async def _extract_comparison_gemini(ctx: EnrichedContext, gemini_client) -> list:
    """Use Gemini to resolve comparison product names."""
    try:
        prompt = COMPARE_PROMPT.format(message=ctx.raw_message)
        response = await gemini_client.generate(prompt)
        ctx.gemini_calls += 1

        text = response.strip()
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = re.sub(r"```\s*$", "", text)
        result = json.loads(text.strip())
        return result.get("products", [])

    except Exception as e:
        logger.warning(f"Gemini comparison extraction failed: {e}")
        # Fallback: split by "vs" or "or"
        parts = re.split(r"\s+(?:vs\.?|versus|or|and)\s+", ctx.raw_message, flags=re.IGNORECASE)
        # Clean up
        cleaned = []
        for p in parts:
            p = re.sub(r"^(compare|which is better|difference between|between)\s+", "", p.strip(), flags=re.IGNORECASE)
            p = p.strip(" ?!.")
            if p and len(p) > 2:
                cleaned.append(p)
        return cleaned[:2]


# ─────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────

async def extract_constraints(ctx: EnrichedContext, gemini_client=None) -> EnrichedContext:
    """
    Extract hard constraints, soft preferences, and comparison targets.
    
    Rule-based for everything except COMPARE entity resolution.
    """
    msg = ctx.raw_message

    # Skip extraction for CHITCHAT
    if ctx.intent == "CHITCHAT":
        return ctx

    # ── Rule-based extraction ──
    price = _extract_price(msg)
    brands_pref, brands_excl = _extract_brand(msg)
    category = _extract_category(msg)
    specs = _extract_specs(msg)
    soft_prefs = _extract_soft_preferences(msg)

    # Build hard constraints
    hard = {}
    if price.get("price_max"): hard["price_max"] = price["price_max"]
    if price.get("price_min"): hard["price_min"] = price["price_min"]
    if category: hard["category"] = category
    if brands_excl: hard["brand_exclusion"] = brands_excl
    if specs: hard["specs"] = specs

    # COMPARE → extract product names
    if ctx.intent == "COMPARE":
        if gemini_client:
            ctx.comparison_products = await _extract_comparison_gemini(ctx, gemini_client)
        else:
            # Basic fallback
            parts = re.split(r"\s+(?:vs\.?|versus)\s+", msg, flags=re.IGNORECASE)
            ctx.comparison_products = [p.strip(" ?!.") for p in parts if len(p.strip()) > 2][:2]

    # ── Apply to context ──
    ctx.hard_constraints = hard
    ctx.soft_preferences = list(set(soft_prefs + ctx.soft_preferences))
    ctx.brand_preferences = list(set(brands_pref + ctx.brand_preferences))
    if brands_excl:
        ctx.brand_exclusions = list(set(brands_excl + ctx.brand_exclusions))

    # Update budget
    if hard.get("price_max"):
        ctx.budget_ceiling = hard["price_max"]
    if ctx.budget_ceiling and not ctx.budget_signal:
        if ctx.budget_ceiling < 5000: ctx.budget_signal = "low"
        elif ctx.budget_ceiling < 25000: ctx.budget_signal = "moderate"
        elif ctx.budget_ceiling < 80000: ctx.budget_signal = "premium"
        else: ctx.budget_signal = "luxury"

    logger.info(f"Constraints — hard: {ctx.hard_constraints}, soft: {ctx.soft_preferences}, brands: {ctx.brand_preferences}")
    return ctx
