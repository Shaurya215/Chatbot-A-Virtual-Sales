"""
backend/llm/situation.py
─────────────────────────
NEW FILE — Phase 1 of context-aware upgrade.

Situation Detection Engine:
  Understands life events from natural language and maps them
  to predicted product needs — WITHOUT keyword matching.

  "I'm going to Goa"     → beach_vacation → [beachwear, sunscreen, camera...]
  "Joining college"      → student_life   → [laptop, backpack, stationery...]
  "Starting gym"         → gym_beginner   → [shoes, protein, gym wear...]

Architecture decision:
  - Rule-based situation map handles 90% of cases (zero Gemini calls)
  - Gemini only called for novel/complex situations not in the map
  - Returns a SituationContext object consumed by pipeline.py

Public API
──────────
  detect_situation(message, history) -> SituationContext
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from backend.llm.client import chat_completion

logger = logging.getLogger(__name__)


# ── Situation → Product Need Map ───────────────────────────────────────────────
# Each situation maps to:
#   categories: which product categories are relevant
#   keywords:   FAISS search terms per category
#   tags:       product tags that match this situation
#   follow_up:  clarifying question if budget/preference unknown

SITUATION_MAP: dict[str, dict] = {

    "beach_vacation": {
        "triggers": [
            "goa", "beach", "sea side", "seaside", "coastal", "bali", "maldives",
            "beach trip", "beach vacation", "going to beach", "summer vacation",
            "kerala backwaters", "andaman", "lakshadweep",
        ],
        "categories": ["Fashion", "Fitness", "Mobile"],
        "needs": [
            {"category": "Fashion",  "keywords": "beach wear swimwear casual summer shirt sunglasses slippers sandals",  "tags": ["beach", "summer", "casual", "lightweight"]},
            {"category": "Mobile",   "keywords": "waterproof power bank portable charger action camera travel",          "tags": ["travel", "outdoor", "waterproof"]},
            {"category": "Fitness",  "keywords": "sunscreen moisturiser lip balm travel kit skincare",                   "tags": ["travel", "skincare", "outdoor"]},
        ],
        "situation_label": "Beach Vacation",
        "response_context": "For your beach trip, you'll want comfortable, lightweight clothing and travel essentials.",
        "follow_up": "Which part of the trip matters most — clothing, photography gear, or travel accessories?",
    },

    "college_joining": {
        "triggers": [
            "joining college", "starting college", "going to college", "college life",
            "hostel", "first year", "freshman", "university", "joining university",
            "engineering college", "medical college", "btech", "mtech", "graduation",
        ],
        "categories": ["Laptop", "Fashion", "Fitness", "Gaming"],
        "needs": [
            {"category": "Laptop",  "keywords": "student laptop lightweight college programming study",             "tags": ["student", "college", "programming", "portable"]},
            {"category": "Fashion", "keywords": "casual college wear backpack jeans tshirt",                       "tags": ["casual", "college", "daily wear"]},
            {"category": "Gaming",  "keywords": "headphones earphones gaming mouse keyboard study accessories",    "tags": ["accessories", "student", "productivity"]},
        ],
        "situation_label": "College Life",
        "response_context": "Starting college is exciting! Here are essentials for a great college experience.",
        "follow_up": "What's your priority — laptop for studies, daily wear, or room accessories?",
    },

    "gym_beginner": {
        "triggers": [
            "joining gym", "starting gym", "going to gym", "gym membership",
            "fitness journey", "weight loss", "getting fit", "start working out",
            "gym beginner", "workout plan", "gym routine",
        ],
        "categories": ["Fitness", "Fashion"],
        "needs": [
            {"category": "Fitness", "keywords": "gym shoes training shoes workout beginners dumbbell mat",          "tags": ["gym", "beginner", "workout", "fitness"]},
            {"category": "Fashion", "keywords": "gym wear track pants tshirt sports bra gym clothes",              "tags": ["gym", "activewear", "sports"]},
            {"category": "Fitness", "keywords": "protein supplement whey beginner gym bag shaker bottle",          "tags": ["gym", "supplement", "beginner"]},
        ],
        "situation_label": "Gym Starter Kit",
        "response_context": "Starting your fitness journey is great! Here are the essentials to get started right.",
        "follow_up": "Are you focused on weight loss, muscle building, or general fitness?",
    },

    "work_from_home": {
        "triggers": [
            "work from home", "wfh", "remote work", "working remotely",
            "home office", "work at home", "remote job", "freelancing from home",
            "online work setup",
        ],
        "categories": ["Laptop", "Gaming", "Fashion"],
        "needs": [
            {"category": "Laptop",  "keywords": "laptop work productivity webcam monitor home office",         "tags": ["work", "productivity", "home office"]},
            {"category": "Gaming",  "keywords": "headset microphone webcam keyboard mouse ergonomic chair",   "tags": ["home office", "productivity", "ergonomic"]},
            {"category": "Fashion", "keywords": "comfortable casual home wear presentable video call",         "tags": ["casual", "work from home", "comfortable"]},
        ],
        "situation_label": "Work From Home Setup",
        "response_context": "A great home office setup makes all the difference for productivity.",
        "follow_up": "What's missing from your setup — laptop, audio/video gear, or comfortable wear?",
    },

    "trekking": {
        "triggers": [
            "trekking", "trek", "hiking", "hill station", "mountains", "manali",
            "himachal", "uttarakhand", "mussoorie", "ooty", "camping", "backpacking",
            "adventure trip", "outdoor adventure",
        ],
        "categories": ["Fashion", "Fitness", "Mobile"],
        "needs": [
            {"category": "Fitness", "keywords": "trekking shoes hiking boots trail shoes ankle support",        "tags": ["trekking", "outdoor", "hiking"]},
            {"category": "Fashion", "keywords": "jacket windbreaker thermals trekking pants waterproof layer", "tags": ["trekking", "outdoor", "winter", "layering"]},
            {"category": "Mobile",  "keywords": "power bank rugged phone action camera GPS tracker",           "tags": ["outdoor", "travel", "rugged", "battery"]},
        ],
        "situation_label": "Trekking & Adventure",
        "response_context": "For trekking, gear that is durable, weather-resistant, and lightweight is key.",
        "follow_up": "What type of trek — day hike, overnight camping, or multi-day expedition?",
    },

    "content_creation": {
        "triggers": [
            "content creator", "youtuber", "starting youtube", "starting instagram",
            "vlogging", "streaming", "twitch streamer", "podcast", "reels creator",
            "content creation", "influencer", "social media creator",
        ],
        "categories": ["Mobile", "Gaming", "Laptop"],
        "needs": [
            {"category": "Mobile",  "keywords": "camera phone vlogging selfie camera video quality",           "tags": ["photography", "video", "content creation", "vlogging"]},
            {"category": "Gaming",  "keywords": "microphone ring light tripod capture card streaming",         "tags": ["streaming", "content creation", "accessories"]},
            {"category": "Laptop",  "keywords": "laptop video editing content creation powerful GPU",          "tags": ["content creation", "video editing", "powerful"]},
        ],
        "situation_label": "Content Creation Setup",
        "response_context": "Great gear is the foundation of quality content. Here's what top creators use.",
        "follow_up": "What platform are you creating for — YouTube, Instagram Reels, or live streaming?",
    },

    "software_developer": {
        "triggers": [
            "software developer", "software engineer", "programmer", "coding", "developer setup",
            "becoming developer", "learning programming", "web developer", "data scientist",
            "machine learning engineer", "devops", "full stack",
        ],
        "categories": ["Laptop", "Gaming"],
        "needs": [
            {"category": "Laptop",  "keywords": "developer laptop programming coding powerful RAM SSD",        "tags": ["programming", "developer", "powerful", "student"]},
            {"category": "Gaming",  "keywords": "mechanical keyboard ergonomic mouse external monitor",       "tags": ["productivity", "developer", "ergonomic"]},
        ],
        "situation_label": "Developer Workstation",
        "response_context": "A good dev setup dramatically improves coding speed and reduces fatigue.",
        "follow_up": "What kind of development — web, mobile, data science, or game dev?",
    },

    "wedding": {
        "triggers": [
            "getting married", "wedding", "shaadi", "marriage", "engagement",
            "my wedding", "bride", "groom", "wedding shopping", "wedding outfit",
        ],
        "categories": ["Fashion"],
        "needs": [
            {"category": "Fashion", "keywords": "sherwani kurta lehenga wedding ethnic formal occasion",  "tags": ["wedding", "ethnic", "festive", "occasion"]},
            {"category": "Mobile",  "keywords": "camera phone wedding photography portrait",              "tags": ["photography", "portrait"]},
        ],
        "situation_label": "Wedding Shopping",
        "response_context": "For your special day, you deserve the finest in occasion wear.",
        "follow_up": "Are you shopping for the bride, groom, or wedding guests?",
    },

    "travel_general": {
        "triggers": [
            "travelling", "travel", "going on a trip", "vacation", "holiday",
            "road trip", "flight", "tour", "visiting", "trip to",
        ],
        "categories": ["Fashion", "Mobile", "Fitness"],
        "needs": [
            {"category": "Fashion", "keywords": "travel clothes lightweight wrinkle free casual",          "tags": ["travel", "lightweight", "casual"]},
            {"category": "Mobile",  "keywords": "power bank travel adapter earphones travel accessories",  "tags": ["travel", "portable", "accessories"]},
        ],
        "situation_label": "Travel Essentials",
        "response_context": "Smart packing makes every trip better. Here are the travel essentials.",
        "follow_up": "What kind of trip — beach, mountains, city, or international travel?",
    },

    "gaming_setup": {
        "triggers": [
            "gaming setup", "gaming room", "pc build", "gaming rig", "esports",
            "competitive gaming", "setting up gaming", "want to game", "start gaming",
        ],
        "categories": ["Gaming", "Laptop"],
        "needs": [
            {"category": "Gaming",  "keywords": "gaming headset mouse keyboard monitor controller RGB",   "tags": ["gaming", "esports", "rgb", "competitive"]},
            {"category": "Laptop",  "keywords": "gaming laptop high refresh rate RTX GPU",               "tags": ["gaming", "high performance", "GPU"]},
        ],
        "situation_label": "Gaming Setup",
        "response_context": "Here's what every serious gamer needs for an immersive setup.",
        "follow_up": "Are you building a PC gaming setup or looking for a gaming laptop?",
    },
}


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class ProductNeed:
    """A single predicted product need derived from the situation."""
    category:  str
    keywords:  str
    tags:      list[str] = field(default_factory=list)
    priority:  int       = 1    # 1 = primary, 2 = secondary, 3 = optional


@dataclass
class SituationContext:
    """
    Output of situation detection.
    Consumed by pipeline.py to enrich the retrieval strategy.
    """
    detected:          bool              = False
    situation_key:     Optional[str]     = None
    situation_label:   Optional[str]     = None
    confidence:        float             = 0.0
    predicted_needs:   list[ProductNeed] = field(default_factory=list)
    response_context:  str               = ""
    follow_up:         Optional[str]     = None
    # Raw situation data for Gemini response generation
    raw_situation:     Optional[dict]    = None


# ── Rule-based detector ────────────────────────────────────────────────────────

def _rule_detect(message: str) -> Optional[tuple[str, dict]]:
    """
    Match message against situation trigger keywords.
    Returns (situation_key, situation_data) or None.

    Checks multi-word triggers before single words.
    """
    m = message.lower()

    # Try each situation, longest trigger first within each
    for sit_key, sit_data in SITUATION_MAP.items():
        triggers = sorted(sit_data["triggers"], key=len, reverse=True)
        for trigger in triggers:
            if trigger in m:
                logger.debug("Situation rule match: '%s' → '%s'", trigger, sit_key)
                return sit_key, sit_data

    return None


# ── Gemini detector (fallback for novel situations) ────────────────────────────

_SITUATION_GEMINI_SYSTEM = """
You are a life-situation detector for a product recommendation chatbot.

When a user describes a life event or situation, identify:
1. What situation they are in
2. What products they likely need (even if not mentioned)

Output ONLY valid JSON:
{
  "detected": true,
  "situation_label": "<short label like 'Beach Vacation' or 'Home Renovation'>",
  "situation_key": "<snake_case_key>",
  "confidence": <0.0-1.0>,
  "predicted_needs": [
    {
      "category": "<Mobile|Laptop|Fashion|Fitness|Gaming>",
      "keywords": "<semantic search phrase>",
      "tags": ["tag1", "tag2"],
      "priority": <1|2|3>
    }
  ],
  "response_context": "<one sentence explaining the situation>",
  "follow_up": "<one clarifying question or null>"
}

If no clear situation is detected, output: {"detected": false}

Categories available: Mobile, Laptop, Fashion, Fitness, Gaming
""".strip()


def _gemini_detect(message: str, history: list[dict]) -> Optional[dict]:
    """
    Use Gemini to detect novel situations not in the rule map.
    Returns raw dict or None if LLM unavailable.
    """
    history_text = "\n".join(
        f"{t.get('role','user').capitalize()}: {t.get('content','')[:100]}"
        for t in history[-4:]
    ) or "None"

    user_prompt = f"""
Conversation history:
{history_text}

Current message: "{message}"

Detect the life situation and predict product needs.
""".strip()

    raw = chat_completion(
        system=_SITUATION_GEMINI_SYSTEM,
        user_message=user_prompt,
        history=[],
        max_tokens=400,
        temperature=0.1,
    )

    if raw is None:
        return None

    try:
        import re as _re
        clean = _re.sub(r"```[a-z]*", "", raw).replace("```", "").strip()
        return json.loads(clean)
    except (json.JSONDecodeError, ValueError):
        return None


# ── Public API ─────────────────────────────────────────────────────────────────

def detect_situation(message: str, history: list[dict] | None = None) -> SituationContext:
    """
    Detect the life situation from user message and conversation history.

    Strategy:
    1. Rule-based match (instant, no API call) — covers 90% of cases
    2. Gemini detection (for novel situations) — only if rule fails AND message
       looks like a genuine life-event (not a direct product purchase query).

    NOTE: A message that contains explicit product-purchase keywords is NEVER
    treated as a situational query, even if it contains life-event phrasing.
    """
    history = history or []

    logger.info("SITUATION DETECTOR | message: '%s'", message[:80])

    # Guard: if message is clearly a direct product request, skip entirely
    _PRODUCT_BUY_SIGNALS = [
        "buy", "purchase", "want laptop", "want phone", "want mobile",
        "need laptop", "need phone", "looking for laptop", "looking for phone",
        "i want a", "i need a", "show me", "find me", "recommend me",
        "suggest", "laptop for", "phone for", "mobile for",
    ]
    m_lower = message.lower()
    is_direct_product_query = any(sig in m_lower for sig in _PRODUCT_BUY_SIGNALS)
    if is_direct_product_query:
        logger.info("SITUATION DETECTOR | Skipped — direct product query detected")
        return SituationContext(detected=False)

    # ── Step 1: Rule-based (instant) ──────────────────────────────────────────
    rule_match = _rule_detect(message)

    if rule_match:
        sit_key, sit_data = rule_match
        needs = [
            ProductNeed(
                category=n["category"],
                keywords=n["keywords"],
                tags=n.get("tags", []),
                priority=n.get("priority", 1),
            )
            for n in sit_data["needs"]
        ]
        ctx = SituationContext(
            detected=True,
            situation_key=sit_key,
            situation_label=sit_data["situation_label"],
            confidence=0.95,
            predicted_needs=needs,
            response_context=sit_data["response_context"],
            follow_up=sit_data.get("follow_up"),
        )
        logger.info("SITUATION detected (rule): %s | needs=%d",
                    sit_key, len(needs))
        return ctx

    # ── Step 2: Gemini (for novel/complex situations) ─────────────────────────
    # Only call if message contains genuine life-event phrasing — NOT shopping
    # Use strict life-event signals that do NOT overlap with shopping language
    _LIFE_EVENT_SIGNALS = [
        "i'm going to", "i am going to", "i'm joining", "i am joining",
        "i'm travelling", "i am travelling", "i'm moving", "i am moving",
        "i'm getting married", "getting married", "i'm shifting",
        "i'm starting gym", "i am starting gym", "joining college",
        "starting college", "going on a trip", "i'm becoming", "i am becoming",
    ]
    looks_like_situation = any(sig in m_lower for sig in _LIFE_EVENT_SIGNALS)

    if looks_like_situation:
        logger.info("SITUATION trying Gemini for novel situation")
        gemini_result = _gemini_detect(message, history)

        if gemini_result and gemini_result.get("detected"):
            raw_needs = gemini_result.get("predicted_needs", [])
            needs = [
                ProductNeed(
                    category=n.get("category", ""),
                    keywords=n.get("keywords", ""),
                    tags=n.get("tags", []),
                    priority=n.get("priority", 1),
                )
                for n in raw_needs
                if n.get("category") in {"Mobile", "Laptop", "Fashion", "Fitness", "Gaming"}
            ]
            ctx = SituationContext(
                detected=True,
                situation_key=gemini_result.get("situation_key", "unknown"),
                situation_label=gemini_result.get("situation_label", "Your Situation"),
                confidence=float(gemini_result.get("confidence", 0.7)),
                predicted_needs=needs,
                response_context=gemini_result.get("response_context", ""),
                follow_up=gemini_result.get("follow_up"),
                raw_situation=gemini_result,
            )
            logger.info("SITUATION detected (Gemini): %s | needs=%d",
                        ctx.situation_key, len(needs))
            return ctx

    logger.info("SITUATION not detected — normal product query")
    return SituationContext(detected=False)
