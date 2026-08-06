import json
import logging
from dataclasses import dataclass, field
from typing import Optional
from backend.llm.client import chat_completion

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

    def has_mongo_filters(self) -> bool:
        return any([self.category, self.brand, self.min_price is not None, self.max_price is not None, self.min_rating is not None, self.tags])

def _offline_extract(message: str) -> ExtractedQuery:
    """Rule-based fallback when LLM is unavailable. Handles bare budget replies like '50k'."""
    import re as _re
    m = message.lower().strip()
    cat = None
    if "audio" in m or "earbud" in m or "headphone" in m or "speaker" in m: cat = "Audio & Wearables"
    elif "office" in m or "stationery" in m or "pen" in m or "bag" in m: cat = "Office & Stationery"
    elif "home" in m or "kitchen" in m or "cookware" in m: cat = "Home & Kitchen"
    elif "travel" in m or "luggage" in m or "suitcase" in m or "backpack" in m: cat = "Travel & Luggage"
    elif "beauty" in m or "skincare" in m or "serum" in m or "cream" in m or "sunscreen" in m: cat = "Beauty & Skincare"
    elif "accessory" in m or "watch" in m or "wallet" in m: cat = "Accessories"
    elif "clothing" in m or "shirt" in m or "pant" in m or "shoe" in m or "sneaker" in m or "wear" in m or "jeans" in m or "hoodie" in m or "t-shirt" in m or "tshirt" in m: cat = "Fashion"
    elif "fitness" in m or "gym" in m or "protein" in m: cat = "Fitness"
    elif "gaming" in m or "mouse" in m: cat = "Gaming"


    brand = None
    brands = [
        "tefal", "l'oréal", "vip", "hawkins", "apple", "caprese", "american tourister", 
        "staedtler", "nasher miles", "nilkamal", "titan", "safari", "boat", "minimalist", 
        "bose", "peter england", "neutrogena", "hidesign", "sony", "lavie", "logitech", 
        "pigeon", "samsung", "bajaj", "borosil", "maybelline", "jbl", "dot & key", 
        "nothing", "kokuyo camlin", "fossil", "uppercase", "fastrack", "cetaphil", 
        "philips", "dailyobjects", "prestige", "dell", "eureka forbes", "wildcraft", 
        "police", "hp", "samsonite", "the ordinary", "milton", "skybags", "classmate", 
        "wonderchef", "lakmé", "plum"
    ]
    for b in brands:
        if b in m:
            brand = b.title() if b != "l'oréal" else "L'Oréal"
            break

    max_price = None
    # Handle: "1 lakh", "1.5 l", "1lac"
    match = _re.search(r"(\d[\d,]*\.?\d*)\s*(lakh|lac|l)\b", m)
    if match:
        max_price = float(match.group(1).replace(",", "")) * 100000
    else:
        # Handle: "50k", "50000", "50,000", "50 k"
        match = _re.search(r"(\d[\d,]*\.?\d*)\s*k\b", m)
        if match:
            max_price = float(match.group(1).replace(",", "")) * 1000
        else:
            match = _re.search(r"\b(\d[\d,]{3,})\b", m)  # raw number >= 1000
            if match:
                max_price = float(match.group(1).replace(",", ""))

    return ExtractedQuery(category=cat, brand=brand, max_price=max_price, keywords=message)


def extract_query(message: str, history: list[dict] = None) -> ExtractedQuery:
    """Extract product requirements. Passes last 4 history turns to the LLM for context."""
    from backend.llm.prompts import EXTRACTOR_SYSTEM

    history = history or []
    history_text = "\n".join(
        f"{t.get('role','user').capitalize()}: {t.get('content','')[:200]}"
        for t in history[-4:]
    ) or "No previous conversation."

    user_prompt = f"""Conversation history:
{history_text}

Current message:
\"{message}\"

Extract structured filters. If the current message is a short reply (e.g. '50000', '50k', 'camera', 'coding'),
it is likely answering a previous follow-up question. Use the history to determine what it refers to.
Return ONLY the JSON."""

    try:
        raw = chat_completion(system=EXTRACTOR_SYSTEM, user_message=user_prompt)
        if not raw:
            return _offline_extract(message)
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(raw[start:end])
            return ExtractedQuery(
                category=data.get("category"),
                brand=data.get("brand"),
                min_price=data.get("min_price"),
                max_price=data.get("max_price"),
                min_rating=data.get("min_rating"),
                purpose=data.get("purpose"),
                features=data.get("features", []),
                color=data.get("color"),
                storage=data.get("storage"),
                ram=data.get("ram"),
                use_case=data.get("use_case"),
                situation=data.get("situation"),
                rating=data.get("rating"),
                keywords=data.get("keywords") or message,
                tags=data.get("tags", []),
                follow_up_needed=data.get("follow_up_needed", False),
                follow_up_question=data.get("follow_up_question", "")
            )
    except Exception as e:
        logger.error(f"Extraction error: {e}")
    return _offline_extract(message)