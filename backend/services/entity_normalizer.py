"""
backend/services/entity_normalizer.py
======================================
Pure deterministic normalization logic.
No LLM calls. No I/O.

Normalizes raw extracted values to canonical forms before slot filling.
"""
import re
from typing import Optional


# ── Budget Normalization ────────────────────────────────────────────────────────

def normalize_budget(text: str) -> Optional[float]:
    """
    Convert any budget string to a float (INR).

    Handles:
        80k         → 80000.0
        1 lakh      → 100000.0
        50-70k      → returns max=70000 (use normalize_budget_range for range)
        ₹40,000     → 40000.0
        1.5 lakh    → 150000.0
        2 cr        → 20000000.0 (unlikely but complete)
    """
    if not text:
        return None
    s = str(text).lower().strip().replace("₹", "").replace(",", "").replace(" ", "")

    # Remove 'under', 'below', 'upto', 'around', 'approx', '~'
    s = re.sub(r"(under|below|upto|around|approx|~|less\s*than|within)", "", s).strip()

    try:
        # Pattern: 1.5lakh / 2 lakh / 1l
        m = re.search(r"(\d+\.?\d*)\s*(lakh|lac|l)\b", s)
        if m:
            return float(m.group(1)) * 100_000

        # Pattern: 2cr / 2 crore
        m = re.search(r"(\d+\.?\d*)\s*(crore|cr)\b", s)
        if m:
            return float(m.group(1)) * 10_000_000

        # Pattern: 80k / 80 k
        m = re.search(r"(\d+\.?\d*)\s*k\b", s)
        if m:
            return float(m.group(1)) * 1_000

        # Plain number ≥ 100
        m = re.search(r"(\d{3,}\.?\d*)", s)
        if m:
            return float(m.group(1))
    except (ValueError, AttributeError):
        pass
    return None


def normalize_budget_range(text: str) -> tuple[Optional[float], Optional[float]]:
    """
    Parse a budget range expression into (min, max).

    Examples:
        "50-70k"        → (50000, 70000)
        "50k to 80k"    → (50000, 80000)
        "50000-80000"   → (50000, 80000)
        "under 80k"     → (None, 80000)
        "above 50k"     → (50000, None)
    """
    s = str(text).lower().strip()

    # "above / over / more than X"
    m = re.search(r"(?:above|over|more than|atleast|at least)\s*([\d,\.]+\s*(?:k|lakh|lac|l|cr)?)", s)
    if m:
        mn = normalize_budget(m.group(1))
        return mn, None

    # "under / below / upto / less than X"
    m = re.search(r"(?:under|below|upto|up to|less than|within|~|around|approx)\s*([\d,\.]+\s*(?:k|lakh|lac|l|cr)?)", s)
    if m:
        mx = normalize_budget(m.group(1))
        return None, mx

    # Range patterns: "50k-80k", "50k to 80k", "50000 - 80000"
    m = re.search(
        r"([\d,\.]+\s*(?:k|lakh|lac|l|cr)?)\s*(?:-|to|–)\s*([\d,\.]+\s*(?:k|lakh|lac|l|cr)?)",
        s,
    )
    if m:
        return normalize_budget(m.group(1)), normalize_budget(m.group(2))

    # Single value — treat as max
    val = normalize_budget(s)
    if val:
        return None, val
    return None, None


# ── Brand Normalization ─────────────────────────────────────────────────────────

# Maps aliases/common misspellings → canonical brand name
BRAND_ALIASES: dict[str, str] = {
    # Apple
    "apple": "Apple", "iphone": "Apple", "macbook": "Apple", "mac": "Apple",
    "ipad": "Apple", "airpods": "Apple", "imac": "Apple",
    # Samsung
    "samsung": "Samsung", "galaxy": "Samsung",
    # OnePlus
    "oneplus": "OnePlus", "one plus": "OnePlus",
    # Google
    "google": "Google", "pixel": "Google",
    # Other Mobile
    "realme": "Realme", "oppo": "OPPO", "vivo": "Vivo",
    "xiaomi": "Xiaomi", "redmi": "Xiaomi", "poco": "POCO",
    "motorola": "Motorola", "moto": "Motorola",
    "nokia": "Nokia", "nothing": "Nothing",
    # Laptops
    "dell": "Dell", "hp": "HP", "lenovo": "Lenovo",
    "asus": "ASUS", "acer": "Acer", "msi": "MSI",
    "lg": "LG", "sony": "Sony", "toshiba": "Toshiba",
    "razer": "Razer",
    # Audio
    "boat": "boAt", "jbl": "JBL", "bose": "Bose",
    "sennheiser": "Sennheiser", "skullcandy": "Skullcandy",
    "sony": "Sony",
    # Fashion / Footwear
    "nike": "Nike", "adidas": "Adidas", "puma": "Puma",
    "reebok": "Reebok", "new balance": "New Balance",
    "converse": "Converse", "crocs": "Crocs", "vans": "Vans",
    "levi": "Levi's", "levis": "Levi's", "levi's": "Levi's",
    "van heusen": "Van Heusen", "allen solly": "Allen Solly",
    "peter england": "Peter England", "arrow": "Arrow",
    # Fitness
    "fastrack": "Fastrack", "garmin": "Garmin",
    # Beauty
    "loreal": "L'Oréal", "l'oreal": "L'Oréal",
    "maybelline": "Maybelline", "lakme": "Lakmé",
    "neutrogena": "Neutrogena", "cetaphil": "Cetaphil",
    "minimalist": "Minimalist", "dot & key": "Dot & Key",
    # Gaming
    "acer predator": "Acer Predator", "asus rog": "ASUS ROG",
    "msi gaming": "MSI", "razer": "Razer",
    # Appliances
    "lg": "LG", "whirlpool": "Whirlpool",
    "bosch": "Bosch", "samsung": "Samsung", "godrej": "Godrej",
    # Other
    "prestige": "Prestige", "philips": "Philips",
}


def normalize_brand(raw: str) -> Optional[str]:
    """Map any brand alias → canonical brand name."""
    if not raw:
        return None
    key = raw.lower().strip()
    return BRAND_ALIASES.get(key, raw.title())


# ── Category Normalization ──────────────────────────────────────────────────────

CATEGORY_ALIASES: dict[str, str] = {
    # Mobile
    "phone": "Mobile", "smartphone": "Mobile", "mobile": "Mobile",
    "android": "Mobile", "iphone": "Mobile", "handset": "Mobile",
    "mobiles": "Mobile", "cell phone": "Mobile",
    # Laptop
    "laptop": "Laptop", "notebook": "Laptop", "macbook": "Laptop",
    "ultrabook": "Laptop", "chromebook": "Laptop",
    "computer": "Laptop", "pc": "Laptop",
    # Fashion
    "shoes": "Fashion", "sneakers": "Fashion", "footwear": "Fashion",
    "clothing": "Fashion", "shirt": "Fashion", "pant": "Fashion",
    "jeans": "Fashion", "jacket": "Fashion", "dress": "Fashion",
    "t-shirt": "Fashion", "tshirt": "Fashion", "shorts": "Fashion",
    "sandals": "Fashion", "heels": "Fashion", "slippers": "Fashion",
    "kurta": "Fashion", "saree": "Fashion", "ethnic": "Fashion",
    "beachwear": "Fashion", "swimwear": "Fashion",
    "apparel": "Fashion", "wear": "Fashion",
    # Fitness
    "protein": "Fitness", "whey": "Fitness",
    "supplements": "Fitness", "dumbbell": "Fitness",
    "gym equipment": "Fitness", "yoga mat": "Fitness",
    "resistance band": "Fitness", "gym": "Fitness",
    # Gaming
    "console": "Gaming", "controller": "Gaming",
    "gaming mouse": "Gaming", "gaming keyboard": "Gaming",
    "gaming headset": "Gaming", "playstation": "Gaming",
    "xbox": "Gaming", "nintendo": "Gaming",
    "gaming laptop": "Laptop",  # special: laptop + gaming purpose
    # Audio & Wearables
    "earphone": "Audio & Wearables", "earphones": "Audio & Wearables",
    "headphone": "Audio & Wearables", "headphones": "Audio & Wearables",
    "earbuds": "Audio & Wearables", "tws": "Audio & Wearables",
    "smartwatch": "Audio & Wearables", "watch": "Audio & Wearables",
    "speaker": "Audio & Wearables", "bluetooth speaker": "Audio & Wearables",
    "wearable": "Audio & Wearables",
    # Beauty & Skincare
    "skincare": "Beauty & Skincare", "skin care": "Beauty & Skincare",
    "beauty": "Beauty & Skincare", "makeup": "Beauty & Skincare",
    "lipstick": "Beauty & Skincare", "serum": "Beauty & Skincare",
    "moisturizer": "Beauty & Skincare", "sunscreen": "Beauty & Skincare",
    "face wash": "Beauty & Skincare", "cleanser": "Beauty & Skincare",
    "toner": "Beauty & Skincare", "foundation": "Beauty & Skincare",
    "concealer": "Beauty & Skincare", "mascara": "Beauty & Skincare",
    "perfume": "Beauty & Skincare", "deodorant": "Beauty & Skincare",
    "shampoo": "Beauty & Skincare", "conditioner": "Beauty & Skincare",
    # Accessories
    "bag": "Accessories", "backpack": "Accessories",
    "handbag": "Accessories", "wallet": "Accessories",
    "sunglasses": "Accessories", "glasses": "Accessories",
    # Home & Kitchen
    "kitchen": "Home & Kitchen", "cookware": "Home & Kitchen",
    "mixer": "Home & Kitchen", "juicer": "Home & Kitchen",
    "washing machine": "Home & Kitchen", "refrigerator": "Home & Kitchen",
    "microwave": "Home & Kitchen", "air conditioner": "Home & Kitchen",
    "ac": "Home & Kitchen", "tv": "Home & Kitchen",
    "television": "Home & Kitchen",
    # Travel & Luggage
    "luggage": "Travel & Luggage", "suitcase": "Travel & Luggage",
    "travel bag": "Travel & Luggage", "trolley": "Travel & Luggage",
    # Office & Stationery
    "pen": "Office & Stationery", "notebook": "Office & Stationery",
    "stationery": "Office & Stationery",
}


def normalize_category(raw: str) -> Optional[str]:
    if not raw:
        return None
    key = raw.lower().strip()
    return CATEGORY_ALIASES.get(key, None)


# ── Feature / Purpose Normalization ────────────────────────────────────────────

FEATURE_ALIASES: dict[str, str] = {
    # Camera
    "camera quality": "camera", "best camera": "camera", "good camera": "camera",
    "camera performance": "camera", "photography": "camera", "camera": "camera",
    # Battery
    "battery backup": "battery", "battery life": "battery",
    "long battery": "battery", "battery performance": "battery", "battery": "battery",
    # Gaming
    "gaming performance": "gaming", "gaming laptop": "gaming", "gaming": "gaming",
    # Performance
    "high performance": "performance", "fast processor": "performance",
    # Video Editing
    "video editing": "video_editing", "video edit": "video_editing",
    "content creation": "video_editing", "editing": "video_editing",
    # Coding / Programming
    "coding": "programming", "programming": "programming",
    "development": "programming", "software development": "programming",
    # General
    "student": "general", "office work": "general",
    # Portability
    "lightweight": "portability", "portable": "portability",
    "thin and light": "portability",
    # Connectivity
    "bluetooth": "bluetooth", "wifi": "wifi", "5g": "5g",
    # Durability
    "waterproof": "waterproof", "water resistant": "waterproof",
    # Sports / Activities
    "running": "running", "jogging": "running",
    "sports": "sports", "gym": "gym", "workout": "gym",
    "cricket": "sports", "football": "sports",
    # Travel
    "travel": "travel", "trekking": "trekking", "hiking": "trekking",
}


def normalize_feature(raw: str) -> str:
    """Normalize a feature/purpose string to canonical form."""
    if not raw:
        return raw
    key = raw.lower().strip()
    return FEATURE_ALIASES.get(key, key)


# ── Color Normalization ─────────────────────────────────────────────────────────

VALID_COLORS = {
    "black", "white", "silver", "grey", "gray", "blue", "red", "green",
    "gold", "rose gold", "purple", "pink", "yellow", "orange", "brown",
    "navy", "mint", "beige", "tan", "copper", "titanium",
}


def normalize_color(raw: str) -> Optional[str]:
    if not raw:
        return None
    key = raw.lower().strip()
    return key if key in VALID_COLORS else raw.lower()


# ── RAM / Storage Normalization ─────────────────────────────────────────────────

def normalize_ram(raw: str) -> Optional[str]:
    """Normalize RAM: '16 gb' → '16GB', '8gb' → '8GB'"""
    if not raw:
        return None
    m = re.search(r"(\d+)\s*(?:gb|g)\b", str(raw).lower())
    if m:
        return f"{m.group(1)}GB"
    return raw


def normalize_storage(raw: str) -> Optional[str]:
    """Normalize Storage: '512 gb' → '512GB', '1tb' → '1TB'"""
    if not raw:
        return None
    s = str(raw).lower()
    m = re.search(r"(\d+)\s*(?:tb|t)\b", s)
    if m:
        return f"{m.group(1)}TB"
    m = re.search(r"(\d+)\s*(?:gb|g)\b", s)
    if m:
        return f"{m.group(1)}GB"
    return raw


# ── Gender Normalization ────────────────────────────────────────────────────────

def normalize_gender(raw: str) -> Optional[str]:
    if not raw:
        return None
    s = raw.lower().strip()
    if s in ("men", "man", "male", "gents", "mens"):
        return "Men"
    if s in ("women", "woman", "female", "ladies", "womens", "girl", "girls"):
        return "Women"
    if s in ("unisex", "both"):
        return "Unisex"
    return raw.title()
