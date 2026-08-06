import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

@dataclass
class ExtractedQuery:
    category: Optional[str] = None
    brand: Optional[str] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    min_rating: Optional[float] = None
    purpose: Optional[str] = None
    features: list = field(default_factory=list)
    color: Optional[str] = None
    storage: Optional[str] = None
    ram: Optional[str] = None
    use_case: Optional[str] = None
    situation: Optional[str] = None
    rating: Optional[str] = None
    keywords: str = ""
    tags: list = field(default_factory=list)
    product_names: list = field(default_factory=list)
    follow_up_needed: bool = False
    follow_up_question: str = ""
    use_cases: list = field(default_factory=list)
    
    # New fields for deterministic extraction
    subcategory: Optional[str] = None
    product: Optional[str] = None
    product_type: Optional[str] = None
    size: Optional[str] = None
    gender: Optional[str] = None
    occasion: Optional[str] = None
    quantity: Optional[str] = None
    material: Optional[str] = None
    budget: Optional[float] = None

    def has_mongo_filters(self) -> bool:
        return any([self.category, self.brand, self.min_price is not None, self.max_price is not None, self.min_rating is not None, self.tags])

def _extract_budget(text: str) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Extract min_price, max_price, and a single budget value from text."""
    min_price, max_price, budget = None, None, None
    text_lower = text.lower().replace(",", "")

    # Range: between X and Y
    m_range = re.search(r"between\s+(?:₹|rs\.?)?\s*([\d\.]+)\s*(k|lakh|lac)?\s+and\s+(?:₹|rs\.?)?\s*([\d\.]+)\s*(k|lakh|lac)?", text_lower)
    if m_range:
        v1, m1, v2, m2 = m_range.groups()
        val1 = float(v1) * (1000 if m1 == 'k' else 100000 if m1 in ('lakh', 'lac') else 1)
        val2 = float(v2) * (1000 if m2 == 'k' else 100000 if m2 in ('lakh', 'lac') else 1)
        return min(val1, val2), max(val1, val2), max(val1, val2)

    # Above X
    m_above = re.search(r"(?:above|over|more than)\s+(?:₹|rs\.?)?\s*([\d\.]+)\s*(k|lakh|lac)?", text_lower)
    if m_above:
        v, m = m_above.groups()
        val = float(v) * (1000 if m == 'k' else 100000 if m in ('lakh', 'lac') else 1)
        return val, None, None

    # Under X / Below X
    m_under = re.search(r"(?:under|below|less than)\s+(?:₹|rs\.?)?\s*([\d\.]+)\s*(k|lakh|lac)?", text_lower)
    if m_under:
        v, m = m_under.groups()
        val = float(v) * (1000 if m == 'k' else 100000 if m in ('lakh', 'lac') else 1)
        return None, val, val

    # Around X
    m_around = re.search(r"(?:around|approx|approximately)\s+(?:₹|rs\.?)?\s*([\d\.]+)\s*(k|lakh|lac)?", text_lower)
    if m_around:
        v, m = m_around.groups()
        val = float(v) * (1000 if m == 'k' else 100000 if m in ('lakh', 'lac') else 1)
        return val * 0.9, val * 1.1, val

    # Exact: ₹5000, 50k, 1.5 lakh
    m_exact = re.search(r"(?:₹|rs\.?)?\s*([\d\.]+)\s*(k|lakh|lac)", text_lower)
    if m_exact:
        v, m = m_exact.groups()
        val = float(v) * (1000 if m == 'k' else 100000 if m in ('lakh', 'lac') else 1)
        return None, val, val

    # Fallback exact number >= 1000
    m_num = re.search(r"(?:₹|rs\.?)?\s*(\d{4,})", text_lower)
    if m_num:
        val = float(m_num.group(1))
        return None, val, val

    return min_price, max_price, budget

def _extract_color(text: str) -> Optional[str]:
    colors = ["black", "blue", "white", "green", "red", "grey", "silver", "gold", "pink", "purple", "brown"]
    text_lower = text.lower()
    for c in colors:
        if re.search(rf"\b{c}\b", text_lower):
            return c.title()
    return None

def _extract_size(text: str) -> Optional[str]:
    sizes = ["xs", "s", "m", "l", "xl", "xxl", "32", "34", "36", "38", "40", "42"]
    text_lower = text.lower()
    for s in sizes:
        if re.search(rf"\b{s}\b", text_lower):
            return s.upper()
    return None

def _extract_use_case(text: str) -> Optional[str]:
    use_cases = {
        "gaming": "Gaming", "coding": "Coding", "office": "Office Work", "college": "College",
        "travel": "Travel", "gym": "Gym", "running": "Running", "photography": "Photography",
        "video editing": "Video Editing", "daily use": "Daily Use", "business": "Business"
    }
    text_lower = text.lower()
    for k, v in use_cases.items():
        if re.search(rf"\b{k}\b", text_lower):
            return v
    return None

def _extract_occasion(text: str) -> Optional[str]:
    occasions = {
        "goa": "Goa Trip", "beach": "Beach", "wedding": "Wedding", "party": "Party",
        "gym": "Gym", "office": "Office", "college": "College", "honeymoon": "Honeymoon",
        "vacation": "Vacation", "winter": "Winter", "summer": "Summer"
    }
    text_lower = text.lower()
    for k, v in occasions.items():
        if re.search(rf"\b{k}\b", text_lower):
            return v
    return None

def _extract_brand(text: str) -> Optional[str]:
    brands = [
        "nike", "adidas", "puma", "reebok", "under armour", "asics", 
        "apple", "samsung", "oneplus", "google", "xiaomi", "vivo", "oppo",
        "dell", "hp", "lenovo", "asus", "acer", "msi", "razer",
        "jbl", "sony", "bose", "sennheiser", "boat", "noise",
        "logitech", "corsair", "steelseries", "hyperx",
        "minimalist", "plum", "cetaphil", "cerave", "neutrogena", "l'oreal", "maybelline", "lakme",
        "muscleblaze", "optimum nutrition", "myprotein", "gnc",
        "titan", "fossil", "casio", "fastrack",
        "american tourister", "safari", "wildcraft", "skybags", "samsonite"
    ]
    text_lower = text.lower()
    for b in brands:
        if re.search(rf"\b{b}\b", text_lower):
            return b.title() if b != "l'oreal" else "L'Oreal"
    return None

def _extract_product_and_category(text: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
    # Canonical mapping: Product -> (Category, Subcategory)
    taxonomy = {
        "T-shirt": ("Fashion", "Clothing"),
        "Oversized T-shirt": ("Fashion", "Clothing"),
        "Polo T-shirt": ("Fashion", "Clothing"),
        "Shirt": ("Fashion", "Clothing"),
        "Formal Shirt": ("Fashion", "Clothing"),
        "Casual Shirt": ("Fashion", "Clothing"),
        "Hoodie": ("Fashion", "Clothing"),
        "Sweatshirt": ("Fashion", "Clothing"),
        "Jacket": ("Fashion", "Clothing"),
        "Winter Jacket": ("Fashion", "Clothing"),
        "Cargo Pants": ("Fashion", "Clothing"),
        "Jeans": ("Fashion", "Clothing"),
        "Gym Shorts": ("Fashion", "Clothing"),
        "Shorts": ("Fashion", "Clothing"),
        "Track Pants": ("Fashion", "Clothing"),
        
        "Sneakers": ("Fashion", "Footwear"),
        "Running Shoes": ("Fashion", "Footwear"),
        "Sports Shoes": ("Fashion", "Footwear"),
        "Formal Shoes": ("Fashion", "Footwear"),
        "Boots": ("Fashion", "Footwear"),
        "Sandals": ("Fashion", "Footwear"),
        "Flip Flops": ("Fashion", "Footwear"),
        "Slippers": ("Fashion", "Footwear"),

        "Cap": ("Fashion", "Accessories"),
        "Belt": ("Fashion", "Accessories"),
        "Wallet": ("Fashion", "Accessories"),
        "Backpack": ("Fashion", "Accessories"),

        "Android Phone": ("Mobile", "Phones"),
        "Smartphone": ("Mobile", "Phones"),
        "Samsung Phone": ("Mobile", "Phones"),
        "OnePlus Phone": ("Mobile", "Phones"),
        "Google Pixel": ("Mobile", "Phones"),
        "iPhone": ("Mobile", "Phones"),
        "iPhone 16": ("Mobile", "Phones"),

        "Charger": ("Mobile", "Accessories"),
        "Power Bank": ("Mobile", "Accessories"),
        "Wireless Earbuds": ("Mobile", "Accessories"),
        "Earphones": ("Mobile", "Accessories"),
        "Headphones": ("Mobile", "Accessories"),
        "Smart Watch": ("Mobile", "Accessories"),
        "Phone Case": ("Mobile", "Accessories"),

        "Laptop": ("Laptop", "Laptop"),
        "Gaming Laptop": ("Laptop", "Laptop"),
        "Business Laptop": ("Laptop", "Laptop"),
        "Student Laptop": ("Laptop", "Laptop"),
        "MacBook": ("Laptop", "Laptop"),
        "MacBook Air": ("Laptop", "Laptop"),

        "Gaming Mouse": ("Gaming", "Accessories"),
        "Gaming Keyboard": ("Gaming", "Accessories"),
        "Gaming Headset": ("Gaming", "Accessories"),
        "Gaming Monitor": ("Gaming", "Monitors"),
        "Gaming Chair": ("Gaming", "Furniture"),
        "Controller": ("Gaming", "Accessories"),

        "Protein Powder": ("Fitness", "Supplements"),
        "Whey Protein": ("Fitness", "Supplements"),
        "Creatine": ("Fitness", "Supplements"),
        "Mass Gainer": ("Fitness", "Supplements"),
        "Gym Bag": ("Fitness", "Accessories"),
        "Water Bottle": ("Fitness", "Accessories"),
        "Yoga Mat": ("Fitness", "Accessories"),
        "Dumbbells": ("Fitness", "Equipment"),

        "Sunscreen": ("Beauty & Skincare", "Skincare"),
        "Face Wash": ("Beauty & Skincare", "Skincare"),
        "Moisturizer": ("Beauty & Skincare", "Skincare"),
        "Serum": ("Beauty & Skincare", "Skincare"),
        "Lip Balm": ("Beauty & Skincare", "Skincare"),
        "Shampoo": ("Beauty & Skincare", "Haircare"),
        "Conditioner": ("Beauty & Skincare", "Haircare"),
        "Perfume": ("Beauty & Skincare", "Fragrance"),
        "Lipstick": ("Beauty & Skincare", "Makeup"),
    }

    aliases = {
        "tee": "T-shirt",
        "tshirt": "T-shirt",
        "t-shirt": "T-shirt",
        "hoodie": "Hoodie",
        "denim": "Jeans",
        "blue jeans": "Jeans",
        "jeans": "Jeans",
        "mouse": "Gaming Mouse",
        "buds": "Wireless Earbuds",
        "earpods": "Wireless Earbuds",
        "earbuds": "Wireless Earbuds",
        "phone": "Smartphone",
        "mobile": "Smartphone",
        "cream": "Moisturizer",
        "sun cream": "Sunscreen",
        "nike shoes": "Running Shoes" # Alias for mapping Nike specifically to shoes in this context
    }

    text_lower = text.lower()

    # 1. First check explicit phrases mapped to aliases
    for alias, canonical in sorted(aliases.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(rf"\b{alias}\b", text_lower):
            cat, subcat = taxonomy.get(canonical, (None, None))
            if cat: return canonical, cat, subcat

    # 2. Then check taxonomy keys
    for prod in sorted(taxonomy.keys(), key=len, reverse=True):
        if re.search(rf"\b{prod.lower()}\b", text_lower):
            cat, subcat = taxonomy[prod]
            return prod, cat, subcat

    return None, None, None

def extract_query(message: str, history: list[dict] = None) -> ExtractedQuery:
    """Fully deterministic Entity Extraction without LLM dependency."""
    
    # 1. Product, Category, Subcategory
    product, category, subcategory = _extract_product_and_category(message)
    
    # 2. Budget
    min_price, max_price, budget = _extract_budget(message)
    
    # 3. Attributes
    color = _extract_color(message)
    size = _extract_size(message)
    brand = _extract_brand(message)
    use_case = _extract_use_case(message)
    occasion = _extract_occasion(message)
    
    # Ensure backward compatibility with pipeline assumptions
    purpose = use_case
    keywords = message.strip()
    
    return ExtractedQuery(
        category=category,
        subcategory=subcategory,
        product=product,
        product_type=product,  # mapping product_type to product
        brand=brand,
        min_price=min_price,
        max_price=max_price,
        budget=budget,
        color=color,
        size=size,
        use_case=use_case,
        purpose=purpose,
        occasion=occasion,
        keywords=keywords
    )