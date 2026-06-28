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
    keywords: str = ""
    tags: list = field(default_factory=list)
    product_names: list = field(default_factory=list)
    follow_up_needed: bool = False
    follow_up_question: str = ""
    use_cases: list = field(default_factory=list)

    def has_mongo_filters(self) -> bool:
        return any([self.category, self.brand, self.min_price is not None, self.max_price is not None, self.min_rating is not None, self.tags])


def extract_query(message: str, history: list[dict] = None) -> ExtractedQuery:
    prompt = "Extract product requirements from the user message into JSON.\nFields: category, brand, min_price (number), max_price (number), min_rating (number), keywords (string), tags (list of strings), follow_up_needed (bool), follow_up_question (string)."
    try:
        raw = chat_completion(system=prompt, user_message=message)
        if not raw:
            return ExtractedQuery(keywords=message)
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
                keywords=data.get("keywords") or message,
                tags=data.get("tags", []),
                follow_up_needed=data.get("follow_up_needed", False),
                follow_up_question=data.get("follow_up_question", "")
            )
    except Exception as e:
        logger.error(f"Extraction error: {e}")
    return ExtractedQuery(keywords=message)