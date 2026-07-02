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
    # FIX 1: Use the proper prompts that include history so slot-filling works
    # across turns (budget stated in turn 1 carries into turn 2, etc.)
    from backend.llm.prompts import EXTRACTOR_SYSTEM, EXTRACTOR_USER

    history = history or []

    # Serialize last 6 turns for context — enough for slot resolution
    history_text = ""
    if history:
        lines = []
        for turn in history[-6:]:
            role = turn.get("role", "user").capitalize()
            lines.append(f"{role}: {turn.get('content', '')[:200]}")
        history_text = "\n".join(lines)
    else:
        history_text = "No previous conversation."

    user_prompt = EXTRACTOR_USER.format(history=history_text, message=message)

    try:
        raw = chat_completion(system=EXTRACTOR_SYSTEM, user_message=user_prompt, max_tokens=300, temperature=0.0)
        if not raw:
            return ExtractedQuery(keywords=message)
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(raw[start:end])
            # FIX 2: Populate product_names field — used by database.search_by_exact_names()
            # The prompt can return "product_names" when user says "do you have X" or
            # when a compare query slips through as RECOMMEND
            return ExtractedQuery(
                category       = data.get("category"),
                brand          = data.get("brand"),
                min_price      = data.get("min_price"),
                max_price      = data.get("max_price"),
                min_rating     = data.get("min_rating"),
                keywords       = data.get("keywords") or message,
                tags           = data.get("tags", []),
                product_names  = data.get("product_names", []),   # FIX 2: was always []
                use_cases      = data.get("use_cases", []),
                follow_up_needed     = data.get("follow_up_needed", False),
                follow_up_question   = data.get("follow_up_question", ""),
            )
    except Exception as e:
        logger.error(f"Extraction error: {e}")
    return ExtractedQuery(keywords=message)