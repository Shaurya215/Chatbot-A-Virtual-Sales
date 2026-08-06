"""
Intent Classifier — Rule-Based First, Gemini Fallback
=======================================================
Six intents cover every user message:
  RECOMMEND — suggest products, situation-based requests
  COMPARE   — X vs Y, which is better
  FILTER    — structured query with explicit constraints
  EXPLORE   — browsing, not ready to buy yet
  FOLLOWUP  — refine/continue previous results
  CHITCHAT  — greeting, thanks, off-topic

Rule-based handles ~80%. Gemini only for genuinely ambiguous messages.
This alone saves 60-70% Gemini API costs.

MODIFIED FILE — Replace backend/llm/intent.py
"""

import re
import json
import logging
from .context import EnrichedContext, context_summary_for_llm

logger = logging.getLogger(__name__)

# Intent constants
RECOMMEND = "RECOMMEND"
COMPARE   = "COMPARE"
FILTER    = "FILTER"
EXPLORE   = "EXPLORE"
FOLLOWUP  = "FOLLOWUP"
CHITCHAT  = "CHITCHAT"


def _match(text: str, patterns: list[str]) -> bool:
    """Check if text matches any regex pattern."""
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


# ─────────────────────────────────────────────────────────
# RULE-BASED CLASSIFICATION
# ─────────────────────────────────────────────────────────

def _classify_rules(ctx: EnrichedContext) -> tuple[str, float]:
    """
    Rule-based intent classification.
    Returns (intent, confidence). Confidence < 0.6 = uncertain → use Gemini.
    """
    msg = ctx.raw_message.strip()
    ml = msg.lower()
    word_count = len(ml.split())

    # ── CHITCHAT: greetings, thanks, short pleasantries ──
    chitchat = [
        r"^(hi|hello|hey|hii+|good\s*(morning|evening|afternoon|night)|yo|sup)\s*[!.?]*$",
        r"^(thanks|thank\s*you|thank\s*u|thx|bye|goodbye|see\s*you|ok|okay|sure|great|cool|nice|got\s*it|alright)\s*[!.?]*$",
        r"^(what can you do|who are you|help|how does this work)\s*[?!.]*$",
    ]
    if word_count <= 6 and _match(ml, chitchat):
        return CHITCHAT, 0.95

    # ── COMPARE: explicit comparison signals ──
    compare = [
        r"\bvs\.?\b",
        r"\bversus\b",
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bwhich\s+(is|one|are)\s+(better|best|good|worth)\b",
        r"\bdifference\s+between\b",
        r"\bbetter\s+(between|among)\b",
        r"(.+)\s+or\s+(.+)\s*\?",  # "X or Y?"
    ]
    if _match(ml, compare):
        return COMPARE, 0.90

    # ── FOLLOWUP: references to previous results ──
    followup = [
        r"\b(show\s*(me)?\s*more)\b",
        r"\b(something|anything)\s*(cheaper|expensive|better|similar|like\s*(this|that|these|those))\b",
        r"\b(cheaper|less\s*expensive|budget|affordable|lower\s*price)\s*(option|one|alternative)?s?\b",
        r"\b(more\s*expensive|premium|high.?end|costlier)\s*(option|one)?s?\b",
        r"\b(only|just|filter)\s+\w+",  # "only Dell", "just Nike"
        r"\b(in|with|color)\s+(blue|red|black|white|green|pink|grey|gray|silver|gold)\b",
        r"\b(bigger|smaller|lighter|heavier|faster|thinner)\b",
        r"\bnot\s+(this|that|these)\b",
        r"\b(don'?t\s+like|too\s+(heavy|big|small|expensive|cheap|slow|bulky))\b",
        r"\b(previous|last|earlier|those|that\s+one|the\s+first|the\s+second)\b",
        r"\b(remove|exclude|without)\b",
        r"\b(compare\s+these|compare\s+them)\b",
        r"\b(add\s+to|bookmark|save|shortlist)\b",
    ]
    if ctx.turn_count > 0 and _match(ml, followup):
        return FOLLOWUP, 0.85

    # ── FILTER: has hard constraints (price, specs) ──
    filter_patterns = [
        r"\bunder\s*₹?\s*[\d,]+\b",
        r"\babove\s*₹?\s*[\d,]+\b",
        r"\bbetween\s*₹?\s*[\d,]+\s*(and|to|-)\s*₹?\s*[\d,]+\b",
        r"\b(less|more)\s+than\s*₹?\s*[\d,]+\b",
        r"\b(below|within|upto|up\s*to|max|budget)\s*₹?\s*[\d,]+\b",
        r"\b\d+\s*gb\s*(ram|storage|ssd|hdd)\b",
        r"\b\d+\s*inch\b",
        r"\b\d+\s*mah\b",
        r"\b\d+\s*mp\b",
    ]
    if _match(ml, filter_patterns):
        return FILTER, 0.82

    # ── EXPLORE: browsing, information seeking ──
    explore = [
        r"\bwhat\s+(types?|kinds?|varieties|options)\s+(of|are)\b",
        r"\btell\s+me\s+about\b",
        r"\bwhat\s+are\s+(the\s+)?(best|top|popular|trending|latest|new)\b",
        r"\bexplain\b",
        r"\bcategories\b",
        r"\brange\s+of\b",
        r"\bwhat\s+(laptop|phone|camera|shoe)s?\s+(are|is)\b",
        r"\blist\s+(all|the)\b",
    ]
    if _match(ml, explore):
        return EXPLORE, 0.80

    # ── RECOMMEND: product request or situation-based ──
    recommend = [
        r"\brecommend\b", r"\bsuggest\b", r"\bbest\b",
        r"\bshould\s+i\s+(buy|get)\b", r"\bwhat\s+should\b",
        r"\bneed\b", r"\blooking\s+for\b", r"\bwant\b",
        r"\bshow\s+me\b", r"\bfind\s+me\b", r"\bsearch\b",
        r"\bgood\s+(laptop|phone|camera|headphone|earphone|shoe|watch)\b",
        r"\bi'?m\s+(going|joining|starting|getting|working|moving|becoming|planning)\b",
    ]
    if _match(ml, recommend):
        return RECOMMEND, 0.82

    # ── Situation already detected → RECOMMEND ──
    if ctx.situation and ctx.situation_confidence > 0.6:
        return RECOMMEND, 0.75

    # ── Message contains a known product category → RECOMMEND ──
    categories = [
        "laptop", "phone", "mobile", "camera", "headphone", "earphone",
        "watch", "speaker", "tablet", "monitor", "keyboard", "mouse",
        "shoe", "shoes", "backpack", "bag",
    ]
    if any(cat in ml for cat in categories):
        return RECOMMEND, 0.70

    # ── Uncertain ──
    return "", 0.3


# ─────────────────────────────────────────────────────────
# GEMINI FALLBACK
# ─────────────────────────────────────────────────────────

INTENT_PROMPT = """Classify this user message for a product recommendation chatbot.

Intents (pick exactly ONE):
- RECOMMEND: wants product suggestions (explicit or situational)
- COMPARE: wants to compare specific products
- FILTER: structured query with specific constraints (price, brand, specs)
- EXPLORE: browsing or asking general questions, not ready to buy
- FOLLOWUP: refining or continuing previous recommendations
- CHITCHAT: greeting, thanks, off-topic, non-product conversation

CONVERSATION CONTEXT:
{context_summary}

MESSAGE: "{message}"

Respond with ONLY valid JSON:
{{"intent": "INTENT_NAME", "confidence": 0.0 to 1.0}}"""


async def _classify_gemini(ctx: EnrichedContext, gemini_client) -> tuple[str, float]:
    """Gemini fallback for ambiguous messages."""
    try:
        summary = context_summary_for_llm(ctx)
        prompt = INTENT_PROMPT.format(context_summary=summary, message=ctx.raw_message)
        response = await gemini_client.generate(prompt)
        ctx.gemini_calls += 1

        text = response.strip()
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = re.sub(r"```\s*$", "", text)
        result = json.loads(text.strip())
        return result.get("intent", RECOMMEND), result.get("confidence", 0.7)

    except Exception as e:
        logger.warning(f"Gemini intent failed: {e}")
        return RECOMMEND, 0.5


# ─────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────

async def classify_intent(ctx: EnrichedContext, gemini_client=None) -> EnrichedContext:
    """
    Classify intent. Rules first → Gemini only if uncertain.
    Modifies ctx.intent and ctx.intent_confidence.
    """
    intent, confidence = _classify_rules(ctx)

    # Gemini fallback for uncertain cases
    if confidence < 0.6 and gemini_client is not None:
        intent, confidence = await _classify_gemini(ctx, gemini_client)

    # Safety default
    if not intent:
        intent = RECOMMEND
        confidence = 0.5

    ctx.intent = intent
    ctx.intent_confidence = confidence
    logger.info(f"Intent: {ctx.intent} (confidence={ctx.intent_confidence:.2f})")
    return ctx
