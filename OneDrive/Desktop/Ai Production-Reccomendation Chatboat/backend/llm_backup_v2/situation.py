"""
Situation Detector — The Intelligence Layer
=============================================
Detects life situations from user messages and maps them
to product universes (what the user probably needs).

Rule-based for ~80% of common situations (FREE).
Gemini only for complex/ambiguous cases (1 API call).

NEW FILE — Add to backend/llm/situation.py
"""

import json
import re
import logging
from .context import EnrichedContext, context_summary_for_llm

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────
# SITUATION TAXONOMY
# Each situation → product universe + tags + occasion
# ─────────────────────────────────────────────────────────

SITUATION_MAP = {
    # ── TRAVEL ──
    "beach_vacation": {
        "triggers": [
            "goa", "beach", "seaside", "coastal", "maldives", "bali",
            "phuket", "hawaii", "pondicherry", "gokarna", "kovalam",
            "andaman", "lakshadweep", "beach vacation", "beach trip",
            "sea side", "ocean", "snorkeling", "scuba",
        ],
        "implied_needs": [
            "sunglasses", "sunscreen", "beachwear", "slippers",
            "waterproof phone pouch", "power bank", "camera",
            "travel backpack", "casual wear", "hat", "flip flops",
            "beach towel", "dry bag", "swimwear",
        ],
        "categories": ["Fashion", "Electronics", "Fitness", "Mobile Accessories"],
        "tags": ["beach", "summer", "waterproof", "UV-protection", "lightweight", "travel", "casual", "outdoor"],
        "occasion": "leisure_travel",
        "climate": "hot_humid",
        "persona": "casual_traveler",
    },
    "hill_station": {
        "triggers": [
            "manali", "shimla", "ooty", "darjeeling", "mussoorie",
            "nainital", "kodaikanal", "munnar", "coorg", "hill station",
            "mountains", "hill", "cold place", "snow",
        ],
        "implied_needs": [
            "jacket", "sweater", "thermal wear", "warm shoes",
            "gloves", "muffler", "backpack", "camera", "power bank",
            "thermos", "sunscreen", "sunglasses",
        ],
        "categories": ["Fashion", "Electronics", "Fitness"],
        "tags": ["winter", "warm", "thermal", "outdoor", "travel", "cold-weather"],
        "occasion": "leisure_travel",
        "climate": "cold",
        "persona": "traveler",
    },
    "trekking": {
        "triggers": [
            "trekking", "trek", "hiking", "mountaineering", "camping",
            "trail", "himalaya", "kedarkantha", "hampta", "roopkund",
            "chadar trek", "valley of flowers", "backpacking",
        ],
        "implied_needs": [
            "trekking shoes", "hiking backpack", "rain jacket", "torch",
            "headlamp", "power bank", "water bottle", "sunglasses",
            "trekking poles", "thermal wear", "first aid kit", "dry bag",
            "quick-dry clothing", "insulated jacket",
        ],
        "categories": ["Fitness", "Fashion", "Electronics"],
        "tags": ["outdoor", "rugged", "waterproof", "durable", "lightweight", "adventure", "trekking"],
        "occasion": "adventure_travel",
        "climate": "variable",
        "persona": "adventurer",
    },
    "travel_general": {
        "triggers": [
            "travel", "travelling", "trip", "vacation", "holiday",
            "tour", "journey", "abroad", "domestic trip", "flight",
            "road trip", "backpacking trip",
        ],
        "implied_needs": [
            "luggage", "travel backpack", "power bank", "neck pillow",
            "earphones", "universal adapter", "packing cubes",
            "portable charger", "camera", "toiletry bag",
        ],
        "categories": ["Electronics", "Fashion", "Mobile Accessories"],
        "tags": ["travel", "portable", "compact", "lightweight", "durable"],
        "occasion": "travel",
        "climate": "",
        "persona": "traveler",
    },

    # ── LIFE EVENTS ──
    "joining_college": {
        "triggers": [
            "college", "university", "hostel", "campus", "admission",
            "freshman", "first year", "engineering", "btech", "mba",
            "joining college", "college life", "dorm", "pg",
        ],
        "implied_needs": [
            "laptop", "backpack", "headphones", "notebook", "water bottle",
            "mouse", "keyboard", "desk lamp", "power bank", "pen drive",
            "earphones", "tablet", "laptop bag",
        ],
        "categories": ["Laptop", "Electronics", "Fashion", "Mobile Accessories"],
        "tags": ["student", "portable", "budget-friendly", "durable", "everyday", "college"],
        "occasion": "academic",
        "climate": "",
        "persona": "student",
    },
    "new_job": {
        "triggers": [
            "new job", "got a job", "starting job", "joining office",
            "first job", "corporate", "joining company", "office",
            "got placed", "placement",
        ],
        "implied_needs": [
            "formal shoes", "formal shirt", "laptop bag", "watch",
            "backpack", "perfume", "wallet", "belt", "tie",
            "blazer", "laptop", "earphones",
        ],
        "categories": ["Fashion", "Electronics", "Laptop"],
        "tags": ["formal", "professional", "office", "business", "smart"],
        "occasion": "professional",
        "climate": "",
        "persona": "professional",
    },
    "getting_married": {
        "triggers": [
            "married", "wedding", "marriage", "shaadi", "engagement",
            "honeymoon", "bride", "groom", "getting married",
            "wedding shopping", "reception",
        ],
        "implied_needs": [
            "ethnic wear", "jewelry", "grooming kit", "perfume",
            "camera", "luggage", "shoes", "watch", "gift items",
            "makeup kit", "skincare", "wedding shoes",
        ],
        "categories": ["Fashion", "Electronics", "Beauty"],
        "tags": ["premium", "elegant", "gift", "festive", "formal", "luxury", "wedding"],
        "occasion": "wedding",
        "climate": "",
        "persona": "celebration",
    },
    "having_baby": {
        "triggers": [
            "baby", "newborn", "pregnant", "expecting", "child",
            "infant", "new parent", "first child", "nursery",
        ],
        "implied_needs": [
            "baby monitor", "diaper bag", "stroller", "baby carrier",
            "baby clothes", "feeding bottle", "sterilizer", "baby camera",
        ],
        "categories": ["Electronics", "Fashion", "Baby"],
        "tags": ["baby", "safe", "gentle", "parenting", "infant"],
        "occasion": "parenting",
        "climate": "",
        "persona": "new_parent",
    },
    "moving_homes": {
        "triggers": [
            "moving", "new house", "new flat", "shifting", "new apartment",
            "house warming", "furnishing", "decorating home",
        ],
        "implied_needs": [
            "curtains", "bedsheets", "kitchen appliances", "smart bulbs",
            "storage organizers", "cleaning supplies", "furniture",
            "wifi router", "smart speaker",
        ],
        "categories": ["Electronics", "Home", "Appliances"],
        "tags": ["home", "household", "furniture", "appliances", "interior"],
        "occasion": "home_setup",
        "climate": "",
        "persona": "homemaker",
    },

    # ── ACTIVITIES ──
    "starting_gym": {
        "triggers": [
            "gym", "workout", "exercise", "fitness", "bodybuilding",
            "crossfit", "weight training", "muscle", "bulk", "joining gym",
            "start gym", "fitness journey",
        ],
        "implied_needs": [
            "gym shoes", "sports wear", "gym bag", "water bottle",
            "fitness tracker", "wireless earbuds", "resistance bands",
            "yoga mat", "protein shaker", "gym gloves", "sports bra",
        ],
        "categories": ["Fitness", "Fashion", "Electronics"],
        "tags": ["gym", "athletic", "breathable", "durable", "grip", "sweat-resistant", "sports"],
        "occasion": "fitness",
        "climate": "",
        "persona": "fitness_beginner",
    },
    "running": {
        "triggers": [
            "running", "marathon", "jogging", "5k", "10k",
            "half marathon", "morning run", "runner",
        ],
        "implied_needs": [
            "running shoes", "sports watch", "fitness band",
            "wireless earbuds", "running shorts", "sports tshirt",
            "water bottle", "arm band", "compression socks",
        ],
        "categories": ["Fitness", "Electronics", "Fashion"],
        "tags": ["running", "athletic", "cushioning", "breathable", "lightweight", "grip"],
        "occasion": "fitness",
        "climate": "",
        "persona": "runner",
    },
    "yoga": {
        "triggers": [
            "yoga", "meditation", "stretching", "pilates",
            "yoga class", "flexibility",
        ],
        "implied_needs": [
            "yoga mat", "yoga pants", "sports bra", "yoga blocks",
            "resistance bands", "yoga strap", "water bottle",
        ],
        "categories": ["Fitness", "Fashion"],
        "tags": ["yoga", "flexible", "comfortable", "stretchy", "breathable"],
        "occasion": "fitness",
        "climate": "",
        "persona": "yoga_practitioner",
    },
    "content_creation": {
        "triggers": [
            "youtube", "content creator", "vlogging", "streaming",
            "podcast", "instagram", "influencer", "reel", "thumbnail",
            "youtuber", "streamer", "video editing",
        ],
        "implied_needs": [
            "camera", "tripod", "ring light", "microphone", "laptop",
            "green screen", "SD card", "hard drive", "monitor",
            "webcam", "capture card", "gimbal", "softbox light",
        ],
        "categories": ["Electronics", "Laptop", "Camera", "Mobile Accessories"],
        "tags": ["creative", "professional", "high-quality", "4K", "streaming", "recording"],
        "occasion": "creative_professional",
        "climate": "",
        "persona": "creator",
    },
    "gaming": {
        "triggers": [
            "gaming", "gamer", "esports", "competitive gaming",
            "game streaming", "pc gaming", "console", "fps",
            "battle royale", "mmorpg", "valorant", "pubg",
        ],
        "implied_needs": [
            "gaming laptop", "gaming mouse", "gaming keyboard",
            "gaming headset", "monitor", "controller", "mousepad",
            "gaming chair", "webcam", "capture card", "gaming phone",
        ],
        "categories": ["Laptop", "Electronics", "Mobile", "Gaming"],
        "tags": ["gaming", "high-refresh", "RGB", "performance", "competitive", "low-latency"],
        "occasion": "gaming",
        "climate": "",
        "persona": "gamer",
    },
    "software_developer": {
        "triggers": [
            "software developer", "programmer", "coding", "developer",
            "software engineer", "web developer", "coder", "full stack",
            "backend developer", "frontend developer", "devops",
        ],
        "implied_needs": [
            "laptop", "monitor", "mechanical keyboard", "ergonomic mouse",
            "headphones", "laptop stand", "usb hub", "webcam",
            "external SSD", "desk mat", "monitor arm",
        ],
        "categories": ["Laptop", "Electronics", "Mobile Accessories"],
        "tags": ["high-performance", "developer", "productivity", "ergonomic", "fast", "multi-monitor"],
        "occasion": "professional",
        "climate": "",
        "persona": "developer",
    },

    # ── ENVIRONMENTS ──
    "work_from_home": {
        "triggers": [
            "work from home", "wfh", "remote work", "home office",
            "freelance", "remote job", "work remotely", "hybrid work",
        ],
        "implied_needs": [
            "laptop", "laptop stand", "webcam", "noise-cancelling headphones",
            "ergonomic chair", "desk", "mouse", "keyboard", "monitor",
            "ring light", "usb hub", "cable organizer", "desk lamp",
        ],
        "categories": ["Laptop", "Electronics", "Mobile Accessories"],
        "tags": ["ergonomic", "productivity", "comfort", "professional", "home-office", "quiet"],
        "occasion": "professional",
        "climate": "",
        "persona": "remote_worker",
    },
    "rainy_season": {
        "triggers": [
            "monsoon", "rainy season", "rain", "waterproof",
            "umbrella", "monsoon shopping",
        ],
        "implied_needs": [
            "umbrella", "rain jacket", "waterproof shoes", "rain cover",
            "waterproof backpack", "waterproof phone pouch",
        ],
        "categories": ["Fashion", "Fitness"],
        "tags": ["waterproof", "rain", "monsoon", "water-resistant"],
        "occasion": "seasonal",
        "climate": "rainy",
        "persona": "seasonal_shopper",
    },
    "summer": {
        "triggers": [
            "summer", "hot weather", "heat wave", "scorching",
            "summer shopping", "summer essentials",
        ],
        "implied_needs": [
            "sunglasses", "sunscreen", "cotton clothes", "water bottle",
            "cap", "hat", "cooling towel", "portable fan", "light footwear",
        ],
        "categories": ["Fashion", "Electronics"],
        "tags": ["summer", "cotton", "breathable", "UV-protection", "light", "cool"],
        "occasion": "seasonal",
        "climate": "hot",
        "persona": "seasonal_shopper",
    },
}


# ─────────────────────────────────────────────────────────
# RULE-BASED DETECTION (fast, free, handles ~80%)
# ─────────────────────────────────────────────────────────

def _detect_rules(message: str) -> dict | None:
    """Match message against known situation patterns."""
    msg_lower = message.lower()

    best_match = None
    best_score = 0

    for situation_name, data in SITUATION_MAP.items():
        score = 0
        for trigger in data["triggers"]:
            if trigger in msg_lower:
                # Multi-word triggers score higher (more specific)
                word_count = len(trigger.split())
                score += word_count * 2
        if score > best_score:
            best_score = score
            best_match = (situation_name, data)

    if best_match and best_score >= 2:
        name, data = best_match
        confidence = min(0.95, 0.55 + (best_score * 0.08))
        return {
            "situation": name,
            "confidence": round(confidence, 2),
            "implied_needs": data["implied_needs"],
            "categories": data["categories"],
            "tags": data["tags"],
            "occasion": data["occasion"],
            "climate": data["climate"],
            "persona": data["persona"],
            "source": "rules",
        }
    return None


# ─────────────────────────────────────────────────────────
# GEMINI DETECTION (for complex/ambiguous cases)
# ─────────────────────────────────────────────────────────

SITUATION_PROMPT = """You are an AI shopping assistant that understands life situations.

Analyze the user's message and conversation context to detect their life situation.

CONVERSATION CONTEXT:
{context_summary}

CURRENT MESSAGE:
"{message}"

Your job: Identify what life situation or activity the user is in, and predict
what products they would need — even products they haven't mentioned.

For example:
- "I'm going to Goa" → beach_vacation → sunglasses, beachwear, camera, sunscreen, slippers
- "I'm joining college" → joining_college → laptop, backpack, headphones, water bottle
- "I'm starting gym" → starting_gym → gym shoes, sportswear, water bottle, earbuds

Respond with ONLY valid JSON (no markdown, no backticks, no explanation):
{{
    "situation": "short_snake_case_name",
    "confidence": 0.0 to 1.0,
    "implied_needs": ["product1", "product2", "product3", ...],
    "categories": ["Category1", "Category2"],
    "tags": ["tag1", "tag2", "tag3"],
    "occasion": "leisure|professional|academic|fitness|gaming|creative|seasonal",
    "climate": "hot|cold|rainy|variable or empty string",
    "persona": "user_type",
    "reasoning": "one sentence why"
}}

If NO life situation is detected (direct product request like "show me laptops"),
return:
{{
    "situation": "direct_request",
    "confidence": 1.0,
    "implied_needs": [],
    "categories": [],
    "tags": [],
    "occasion": "",
    "climate": "",
    "persona": "",
    "reasoning": "Direct product request, no situation"
}}"""


async def _detect_gemini(ctx: EnrichedContext, gemini_client) -> dict | None:
    """Use Gemini for nuanced situations that rules miss."""
    try:
        summary = context_summary_for_llm(ctx)
        prompt = SITUATION_PROMPT.format(
            context_summary=summary,
            message=ctx.raw_message,
        )

        response = await gemini_client.generate(prompt)
        ctx.gemini_calls += 1

        text = response.strip()
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = re.sub(r"```\s*$", "", text)

        result = json.loads(text.strip())
        result["source"] = "gemini"
        return result

    except Exception as e:
        logger.warning(f"Gemini situation detection failed: {e}")
        return None


# ─────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────

async def detect_situation(ctx: EnrichedContext, gemini_client=None) -> EnrichedContext:
    """
    Detect the user's life situation.

    Strategy:
    1. Rule-based first (free, fast)
    2. If no match AND message looks situational → Gemini
    3. If still nothing → carry forward previous situation from session memory
    """
    msg = ctx.raw_message
    msg_lower = msg.lower()

    # Skip situation detection for very short/direct messages
    skip_words = ["compare", "vs", "cheaper", "expensive", "show me more", "thanks", "hi", "hello", "bye"]
    if any(msg_lower.strip() == w for w in skip_words):
        return ctx

    # Step 1: Rule-based
    result = _detect_rules(msg)

    # Step 2: Gemini for complex cases
    # Only call Gemini if the message LOOKS situational but rules didn't catch it
    if result is None and gemini_client is not None:
        situational_signals = [
            r"i'?m\s+(going|joining|starting|getting|working|moving|becoming|preparing|planning)",
            r"(next week|next month|tomorrow|this weekend|soon|planning to)",
            r"(new job|new house|first time|started|beginning)",
        ]
        looks_situational = any(re.search(p, msg_lower) for p in situational_signals)
        if looks_situational:
            result = await _detect_gemini(ctx, gemini_client)

    # Step 3: Apply results
    if result and result.get("situation") not in ("direct_request", "", None):
        ctx.situation = result["situation"]
        ctx.situation_confidence = result.get("confidence", 0.8)
        ctx.implied_needs = result.get("implied_needs", [])
        ctx.implied_categories = result.get("categories", [])
        ctx.situational_tags = result.get("tags", [])
        ctx.occasion = result.get("occasion", "")
        ctx.climate = result.get("climate", "")
        ctx.persona = result.get("persona", "")

        # Set primary category from first implied category
        if ctx.implied_categories and not ctx.primary_category:
            ctx.primary_category = ctx.implied_categories[0]

        logger.info(
            f"Situation: {ctx.situation} (conf={ctx.situation_confidence}, "
            f"source={result.get('source')}, needs={len(ctx.implied_needs)})"
        )
    else:
        logger.info("No life situation detected — direct request.")

    return ctx
