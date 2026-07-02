"""
backend/llm/intent.py  [UPGRADED]

UPGRADE: Added SITUATIONAL intent to rule-based classifier.
  Life-event phrases ("I'm going", "I'm joining", "I'm starting") are
  detected instantly without an LLM call — then situation.py handles
  the deep analysis.
"""

import json
import logging
import re
from dataclasses import dataclass

from backend.llm.client import chat_completion
from backend.llm.prompts import INTENT_SYSTEM, INTENT_USER

logger = logging.getLogger(__name__)

VALID_INTENTS = {"RECOMMEND", "COMPARE", "FILTER", "CHITCHAT", "UNCLEAR", "SITUATIONAL", "OUT_OF_DOMAIN"}

# ── Rule-based patterns ────────────────────────────────────────────────────────

_CHITCHAT_PATTERNS = [
    r"^(hi|hello|hey|hii|helo|good\s*(morning|evening|afternoon|night)|howdy|sup)\b",
    r"^(thanks?|thank\s*you|thx|ty)\b",
    r"^(bye|goodbye|see\s*you|cya)\b",
    r"^how\s*(are\s*you|r\s*u)\b",
    r"^(ok|okay|got\s*it|sure|alright|cool|great|nice|perfect|awesome)\s*[\.!]*$",
]

# NEW: Out-of-Domain patterns
_OOD_PATTERNS = [
    r"\b(?:buy|rent|find)\s+(?:house|property|apartment|flat|villa|land|real\s+estate)\b",
    r"\b(?:book)\s+(?:a\s+)?(?:hotel|flight|ticket|cab|ride)\b",
    r"\b(?:hire)\s+(?:a\s+)?(?:plumber|electrician|mechanic|doctor|lawyer)\b",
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
_SITUATIONAL_PATTERNS = [
    r"\b(?:i'?m|we|we'?re)\s+(?:going|travelling|visiting|moving|heading)\s+(?:to|for)\b",
    r"\b(?:i'?m|we|we'?re)\s+(?:joining|starting|beginning|planning\s+to\s+start)\b",
    r"\b(?:i|we)\s+(?:am|are|will\s+be)\s+(?:joining|starting|going|moving)\b",
    r"\bjoining\s+(?:the\s+|a\s+)?(college|university|gym|office|company)\b",
    r"\bstarting\s+(?:the\s+|a\s+)?(gym|college|job|work|business|youtube|streaming)\b",
    r"\bgoing\s+to\s+(?:the\s+|a\s+)?(goa|beach|mountains|college|office|trek|wedding|marriage|marrige)\b",
    r"\b(work|working)\s+from\s+home\b",
    r"\bgetting\s+married\b",
    r"\b(wedding|marriage|marrige)\s+(shopping|prep|preparation)\b",
    r"\b(content\s+creator|youtuber|streamer|influencer)\b",
    r"\b(becoming|want\s+to\s+become)\s+a?\s*(developer|programmer|designer)\b",
]


def _rule_based_intent(message: str) -> str | None:
    m = message.lower().strip()

    for pattern in _CHITCHAT_PATTERNS:
        if re.search(pattern, m):
            return "CHITCHAT"

    for pattern in _COMPARE_PATTERNS:
        if re.search(pattern, m):
            return "COMPARE"

    # NEW: Check for situational patterns BEFORE filter patterns
    for pattern in _SITUATIONAL_PATTERNS:
        if re.search(pattern, m):
            return "SITUATIONAL"

    for pattern in _FILTER_PATTERNS:
        if re.search(pattern, m):
            return "FILTER"

    # NEW: Check for Out-Of-Domain
    for pattern in _OOD_PATTERNS:
        if re.search(pattern, m):
            return "OUT_OF_DOMAIN"

    if len(m.split()) <= 2 and not any(
        kw in m for kw in ["phone", "laptop", "shoe", "shirt", "gym", "game", "camera"]
    ):
        return "UNCLEAR"

    return None


@dataclass
class IntentResult:
    intent:     str
    confidence: float
    reason:     str

    @property
    def is_product_intent(self) -> bool:
        return self.intent in {"RECOMMEND", "COMPARE", "FILTER", "SITUATIONAL"}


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
        logger.warning("Intent LLM unavailable — defaulting to RECOMMEND")
        return IntentResult(intent="RECOMMEND", confidence=0.4, reason="LLM unavailable")

    try:
        clean = re.sub(r"```[a-z]*", "", raw).replace("```", "").strip()
        data = json.loads(clean)

        intent = str(data.get("intent", "UNCLEAR")).upper()
        if intent not in VALID_INTENTS:
            intent = "UNCLEAR"

        result = IntentResult(
            intent=intent,
            confidence=float(data.get("confidence", 0.5)),
            reason=str(data.get("reason", "")),
        )
        logger.info("Intent (LLM): %s (%.2f)", result.intent, result.confidence)
        return result

    except (json.JSONDecodeError, KeyError, ValueError) as exc:
        logger.error("Intent parse error: %s | raw: %.100s", exc, raw)
        return IntentResult(intent="RECOMMEND", confidence=0.3, reason="parse error fallback")
