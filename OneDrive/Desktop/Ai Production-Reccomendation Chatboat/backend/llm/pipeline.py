"""
backend/llm/pipeline.py
========================
Central coordinator for the chat pipeline.

Flow:
  run_pipeline(message, session_id)
    ├── memory.get_history()          — load conversation context
    ├── classify_intent()             — CHITCHAT / COMPARE / SITUATIONAL / RECOMMEND / FILTER / UNCLEAR
    ├── [CHITCHAT]  → Gemini chitchat response
    ├── [COMPARE]   → generate_comparison() directly (DB-driven, no FAISS needed)
    ├── [SITUATIONAL] → _resolve_situation() → DB+FAISS search → generate_situation_response()
    ├── [RECOMMEND/FILTER/UNCLEAR] → extract_query() (with history) → parallel DB+FAISS → merge → generate_response()
    └── memory.add_turn() × 2        — persist both turns

WHY this file is the fix:
  Previously there was no coordinator, so:
    - memory was never read or written
    - SITUATIONAL intent was detected but never routed to generate_situation_response()
    - COMPARE was detected but never routed to generate_comparison()
    - Slot-filling context was built in memory.py but never queried
    - Each request was effectively stateless
"""

import asyncio
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Hard timeouts (seconds) — prevent any single stage from hanging the pipeline
_MONGO_TIMEOUT_S  = 5
_FAISS_TIMEOUT_S  = 3
_GEMINI_TIMEOUT_S = 12   # Gemini client.py enforces its own; this is pipeline-level guard


# ── Result dataclass returned to chat.py ─────────────────────────────────────

@dataclass
class PipelineResult:
    response:    str
    products:    list = field(default_factory=list)
    intent:      str  = ""
    session_id:  str  = ""
    fallback:    bool = False


# ── Situation keyword → (situation_key, situation_label, search_keywords) ────
#
# Maps phrases detected in message to a structured situation tuple.
# search_keywords are passed to FAISS to retrieve relevant products.
# Expand this dict to add new life situations — no code changes needed.

_SITUATION_MAP: list[tuple[str, str, str, str]] = [
    # (regex_pattern, situation_key, situation_label, search_keywords)
    # ── Social / Fashion events (NEW) ────────────────────────────────────────
    (r"party|clubbing|night.?out|pub|bar",          "party_night",      "Night Out / Party",    "party wear dress shirt evening shoes accessories"),
    (r"friend.?s?\s+party|birthday\s+party|house\s+party", "party_night", "Friend's Party",      "party outfit dress shirt casual shoes accessories bag"),
    (r"date\s+night|romantic\s+dinner|anniversary",   "date_night",       "Date Night",           "formal dress shirt trousers shoes perfume accessories"),
    (r"office\s+party|corporate\s+event|work\s+event","office_party",     "Office Party",         "smart casual shirt blazer trousers shoes formal"),
    (r"festival|diwali|holi|navratri|eid|puja",        "festival",         "Festival Shopping",    "ethnic wear kurta saree salwar accessories jewellery"),
    (r"casual\s+outing|day\s+out|picnic|brunch",       "casual_outing",    "Casual Outing",        "casual shirt jeans sneakers sunglasses bag"),
    # ── Outdoors / Travel ────────────────────────────────────────────────────
    (r"goa|beach|coastal|seaside",          "beach_vacation",   "Beach Vacation",       "beach wear sunscreen waterproof bag sunglasses shorts"),
    (r"trek|hiking|mountain|camp",          "trekking",         "Trekking / Camping",   "trekking shoes backpack jacket camping gear"),
    (r"travel|trip|vacation|holiday",       "travel_general",   "Travel",               "luggage travel accessories adapter portable charger"),
    # ── Life stage / Education ────────────────────────────────────────────────
    (r"college|university|hostel",          "college_joining",  "Joining College",      "laptop backpack stationery headphones daily wear"),
    (r"school|back.?to.?school",            "back_to_school",   "Back to School",       "school bag stationery shoes uniform casual wear"),
    # ── Health / Fitness ─────────────────────────────────────────────────────
    (r"gym|fitness|workout|exercise",       "gym_beginner",     "Starting Gym",         "gym shoes protein sports wear fitness tracker"),
    (r"yoga|meditation|pilates",            "yoga",             "Yoga / Wellness",      "yoga mat sports wear water bottle fitness accessories"),
    (r"run|running|marathon|jogging",       "running",          "Running",              "running shoes sports wear fitness tracker water bottle"),
    # ── Work / Setup ─────────────────────────────────────────────────────────
    (r"work.?from.?home|wfh|remote.?work", "work_from_home",   "Work From Home",       "laptop monitor webcam headset ergonomic chair"),
    (r"new\s+job|joining\s+(office|work|company)", "new_job",  "New Job",              "formal wear shirt trousers shoes bag laptop accessories"),
    (r"content.?creat|youtube|streaming|influencer", "content_creation", "Content Creation", "camera microphone ring light tripod"),
    (r"developer|programmer|coding.?setup","software_developer","Developer Setup",     "laptop mechanical keyboard monitor coding gear"),
    (r"gaming.?setup|pc.?build|game.?room","gaming_setup",     "Gaming Setup",         "gaming laptop monitor keyboard mouse headset"),
    # ── Life events ───────────────────────────────────────────────────────────
    (r"wedding|getting.?married|shaadi|marriage|marrige",   "wedding",          "Wedding Shopping",     "formal wear ethnic wear accessories jewellery"),
    (r"baby|new.?born|pregnancy|maternity","baby_shopping",    "Baby / Maternity",     "baby clothes baby gear maternity wear accessories"),
    (r"home\s+(decor|setup|moving|new)",   "home_setup",       "Home Setup",           "furniture decor lighting appliances storage"),
]


def _resolve_situation(message: str) -> tuple[str, str, str]:
    """
    Map the user's message to a (situation_key, situation_label, search_keywords) tuple.
    Falls back to generic travel if nothing matches.
    Returns: (key, label, keywords)
    """
    m = message.lower()
    for pattern, key, label, keywords in _SITUATION_MAP:
        if re.search(pattern, m):
            return key, label, keywords
    return "travel_general", "Trip Planning", "travel accessories bags clothing"


def _follow_up_for_situation(situation_key: str) -> Optional[str]:
    """Return a rule-based follow-up question for the situation (no LLM call needed)."""
    from backend.llm.prompts import SITUATION_FOLLOWUPS
    return SITUATION_FOLLOWUPS.get(situation_key)


# ── Slot merger: combine session context with freshly extracted entities ──────

def _merge_slots(ctx, extracted) -> dict:
    """
    Merge SessionContext (accumulated across turns) with the current
    extraction result (this turn only). Session context wins for fields
    the user already stated — extraction wins for newly stated ones.

    Returns a unified entities dict for database.search_products().
    """
    entities: dict = {}

    # Category: prefer freshly extracted (user may narrow down)
    entities["category"] = extracted.category or ctx.preferred_category

    # Brand: prefer freshly extracted
    entities["brand"] = extracted.brand or ctx.preferred_brand

    # Budget: take tightest constraints across both sources
    session_min = ctx.budget_floor
    session_max = ctx.budget_ceiling
    extract_min = extracted.min_price
    extract_max = extracted.max_price

    entities["min_price"] = extract_min if extract_min is not None else session_min
    entities["max_price"] = extract_max if extract_max is not None else session_max

    entities["min_rating"] = extracted.min_rating
    entities["keywords"]   = extracted.keywords or ""
    entities["product_names"] = extracted.product_names or []
    entities["use_cases"]  = extracted.use_cases or []

    return entities


def _update_context_from_extraction(session_id: str, extracted, memory) -> None:
    """Persist newly extracted slots back into session context."""
    updates = {}
    if extracted.category:
        updates["preferred_category"] = extracted.category
    if extracted.brand:
        updates["preferred_brand"] = extracted.brand
    if extracted.min_price is not None:
        updates["budget_floor"] = extracted.min_price
    if extracted.max_price is not None:
        updates["budget_ceiling"] = extracted.max_price
    if extracted.keywords:
        updates["last_keywords"] = extracted.keywords
    if updates:
        memory.update_context(session_id, **updates)


# ── Timeout-guarded wrappers ──────────────────────────────────────────────────

def _run_with_timeout(fn, timeout_s: float, label: str):
    """Run fn() in a thread with a hard timeout. Returns [] / None on timeout."""
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(fn)
        try:
            return fut.result(timeout=timeout_s)
        except FuturesTimeout:
            logger.error("TIMEOUT: %s took >%ds — skipping", label, timeout_s)
            return None
        except Exception as exc:
            logger.error("ERROR in %s: %s", label, exc)
            return None


# ── Main pipeline ─────────────────────────────────────────────────────────────

async def run_pipeline(message: str, session_id: str) -> PipelineResult:
    """
    Central pipeline. Called by chat.py for every user message.

    All imports are local to avoid circular imports and to make each
    stage independently replaceable.
    """
    t_start = time.perf_counter()

    # ── 0. Load modules (local imports to avoid circular deps) ────────────────
    from backend.llm.memory    import memory
    from backend.llm.intent    import classify_intent
    from backend.llm.extractor import extract_query
    from backend.llm.client    import chat_completion
    from backend.llm.prompts   import CHITCHAT_SYSTEM, CHITCHAT_USER, CLARIFY_SYSTEM, CLARIFY_USER
    from backend.llm.responder import (
        generate_response,
        generate_situation_response,
        generate_comparison,
    )
    from backend.database      import search_products
    from backend.faiss_search  import semantic_search
    from backend.merger        import merge_and_rerank

    # ── 1. Ensure session exists and load history + context ───────────────────
    if not memory.session_exists(session_id):
        memory.create_session()
        # Re-register with correct ID
        memory._sessions[session_id] = __import__(
            'backend.llm.memory', fromlist=['Session']
        ).Session(session_id=session_id)

    history = memory.get_history(session_id)
    ctx     = memory.get_context(session_id)

    # ── 2. Intent classification ──────────────────────────────────────────────
    intent_result = classify_intent(message, history)
    intent        = intent_result.intent
    logger.info("Pipeline | session=%s intent=%s msg='%s'", session_id[:8], intent, message[:60])

    # ── 3. Route by intent ────────────────────────────────────────────────────

    # ── CHITCHAT ──────────────────────────────────────────────────────────────
    if intent == "CHITCHAT":
        user_prompt = CHITCHAT_USER.format(message=message)
        reply = _run_with_timeout(
            lambda: chat_completion(system=CHITCHAT_SYSTEM, user_message=user_prompt, max_tokens=120, temperature=0.8),
            _GEMINI_TIMEOUT_S, "gemini-chitchat"
        )
        if not reply:
            reply = "Hey there! 👋 I'm your shopping assistant. What are you looking for today?"
        _persist(memory, session_id, message, reply)
        return PipelineResult(response=reply, intent=intent, session_id=session_id)

    # ── COMPARE ───────────────────────────────────────────────────────────────
    if intent == "COMPARE":
        # Pass session shown_products so fuzzy matcher can resolve "razer book"
        # to a product shown two turns ago without hitting MongoDB again.
        shown = memory.get_shown_products(session_id)
        reply = _run_with_timeout(
            lambda: generate_comparison(message=message, history=history, shown_products=shown),
            _GEMINI_TIMEOUT_S + _MONGO_TIMEOUT_S,
            "compare"
        )
        if not reply:
            reply = "I ran into a timeout while comparing. Please try again in a moment."
        _persist(memory, session_id, message, reply)
        return PipelineResult(response=reply, intent=intent, session_id=session_id)

    # ── SITUATIONAL ───────────────────────────────────────────────────────────
    if intent == "SITUATIONAL":
        situation_key, situation_label, search_keywords = _resolve_situation(message)

        # Persist situation to session context
        memory.update_context(session_id,
                               situation_key=situation_key,
                               situation_label=situation_label)

        # Retrieve products relevant to the situation
        situation_entities = {
            "keywords":   search_keywords,
            "category":   None,
            "brand":      None,
            "min_price":  ctx.budget_floor,
            "max_price":  ctx.budget_ceiling,
            "min_rating": None,
            "product_names": [],
        }

        mongo_results = _run_with_timeout(
            lambda: search_products(situation_entities),
            _MONGO_TIMEOUT_S, "mongo-situation"
        ) or []

        faiss_results = _run_with_timeout(
            lambda: semantic_search(search_keywords.split(), top_k=8),
            _FAISS_TIMEOUT_S, "faiss-situation"
        ) or []

        # Pass situation keywords as use_cases for relevance-first ranking
        situation_use_cases = search_keywords.split()
        products = merge_and_rerank(mongo_results, faiss_results, top_k=6, use_cases=situation_use_cases)

        # Check if we need a follow-up question first
        # (only ask follow-up if we have no products at all)
        if not products:
            follow_up = _follow_up_for_situation(situation_key)
            if follow_up:
                _persist(memory, session_id, message, follow_up)
                return PipelineResult(response=follow_up, products=[], intent=intent, session_id=session_id)

        reply = _run_with_timeout(
            lambda: generate_situation_response(
                message=message,
                situation_label=situation_label,
                situation_context=search_keywords,
                products=products,
                history=history,
            ),
            _GEMINI_TIMEOUT_S, "gemini-situation"
        )
        if not reply:
            reply = _plain_product_list(products, f"For your {situation_label}, here are some suggestions:")

        _track_shown(memory, session_id, products)
        _persist(memory, session_id, message, reply)
        return PipelineResult(response=reply, products=_safe_products(products), intent=intent, session_id=session_id)

    # ── OUT OF DOMAIN ─────────────────────────────────────────────────────────
    if intent == "OUT_OF_DOMAIN":
        reply = "Sorry, I can only recommend products available in my catalog, such as laptops, mobiles, headphones, TVs, cameras, watches, and other supported product categories."
        _persist(memory, session_id, message, reply)
        return PipelineResult(response=reply, products=[], intent=intent, session_id=session_id)

    # ── UNCLEAR ───────────────────────────────────────────────────────────────
    if intent == "UNCLEAR":
        # Check if session context has enough to answer anyway
        if ctx.preferred_category or ctx.situation_key:
            # We have context — treat as RECOMMEND using session slots
            intent = "RECOMMEND"
            # Fall through to RECOMMEND block below
        else:
            user_prompt = CLARIFY_USER.format(message=message, reason="The request is too vague")
            reply = _run_with_timeout(
                lambda: chat_completion(system=CLARIFY_SYSTEM, user_message=user_prompt, max_tokens=100, temperature=0.6),
                _GEMINI_TIMEOUT_S, "gemini-clarify"
            )
            if not reply:
                reply = "I'd love to help! Could you tell me what type of product you're looking for and your budget?"
            _persist(memory, session_id, message, reply)
            return PipelineResult(response=reply, intent=intent, session_id=session_id)

    # ── RECOMMEND / FILTER (and UNCLEAR with context) ─────────────────────────
    # Step A: Extract structured query WITH full history for slot-filling
    extracted = _run_with_timeout(
        lambda: extract_query(message, history),
        _GEMINI_TIMEOUT_S, "extract"
    )

    if extracted is None:
        # Extractor timed out — use session context only
        from backend.llm.extractor import ExtractedQuery
        extracted = ExtractedQuery(keywords=message)

    # Step B: Merge this turn's extraction with accumulated session context
    _update_context_from_extraction(session_id, extracted, memory)
    entities = _merge_slots(ctx, extracted)

    # Step C: Check if extractor flagged a follow-up needed
    # Only ask follow-up if we have NO context at all (first turn + vague)
    if extracted.follow_up_needed and not history and not ctx.preferred_category:
        reply = extracted.follow_up_question or "What type of product are you looking for, and what's your budget?"
        _persist(memory, session_id, message, reply)
        return PipelineResult(response=reply, intent=intent, session_id=session_id)

    # Step D: Parallel DB + FAISS retrieval with timeouts
    mongo_results = _run_with_timeout(
        lambda: search_products(entities),
        _MONGO_TIMEOUT_S, "mongo-search"
    ) or []

    faiss_keywords = (entities.get("keywords") or message).split()
    faiss_results = _run_with_timeout(
        lambda: semantic_search(
            faiss_keywords,
            top_k=10,
            category_filter=entities.get("category"),
        ),
        _FAISS_TIMEOUT_S, "faiss-search"
    ) or []

    # Step E: Merge and re-rank with use-case relevance scoring
    products = merge_and_rerank(
        mongo_results,
        faiss_results,
        category  = entities.get("category"),
        min_price = entities.get("min_price"),
        max_price = entities.get("max_price"),
        min_rating= entities.get("min_rating"),
        brand     = entities.get("brand"),
        top_k     = 5,
        use_cases = entities.get("use_cases") or [],
    )

    # Step F: Generate response
    reply = _run_with_timeout(
        lambda: generate_response(
            message=message,
            intent=intent,
            products=products,
            history=history,
        ),
        _GEMINI_TIMEOUT_S, "gemini-respond"
    )

    if not reply:
        reply = _plain_product_list(products, "Here are some products I found:") if products else \
                "I couldn't find matching products right now. Try adjusting your budget or category."

    _track_shown(memory, session_id, products)
    _persist(memory, session_id, message, reply)

    elapsed = int((time.perf_counter() - t_start) * 1000)
    logger.info("Pipeline done | intent=%s products=%d time=%dms", intent, len(products), elapsed)

    return PipelineResult(
        response=reply,
        products=_safe_products(products),
        intent=intent,
        session_id=session_id,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _persist(memory, session_id: str, user_msg: str, bot_reply: str) -> None:
    """Save both turns to memory — single call site to avoid forgetting."""
    try:
        memory.add_turn(session_id, "user",      user_msg)
        memory.add_turn(session_id, "assistant", bot_reply)
    except Exception as exc:
        logger.error("memory.add_turn failed: %s", exc)


def _track_shown(memory, session_id: str, products: list) -> None:
    """Record which products were shown — both IDs and full objects.
    Full objects enable memory-aware fuzzy name resolution in comparisons."""
    ids = [str(p.get("_id") or p.get("id") or p.get("name", "")) for p in products]
    ids = [i for i in ids if i]
    if ids:
        memory.add_shown_products(session_id, ids, product_objects=products)


def _safe_products(products: list) -> list:
    """Strip MongoDB ObjectId and internal scoring fields before sending to frontend."""
    clean = []
    for p in products:
        d = dict(p)
        d.pop("_id", None)
        d.pop("_faiss_distance", None)
        d.pop("relevance_score", None)
        d.pop("similarity_score", None)
        d.pop("source", None)
        clean.append(d)
    return clean


def _plain_product_list(products: list, header: str) -> str:
    """Fallback text response when Gemini is unavailable."""
    if not products:
        return "I couldn't find matching products right now. Please try a different search."
    lines = [header, ""]
    for p in products[:4]:
        name   = p.get("name",   "Product")
        price  = p.get("price",  "N/A")
        rating = p.get("rating", "N/A")
        lines.append(f"• **{name}** — ₹{price:,} ⭐{rating}" if isinstance(price, (int, float))
                     else f"• **{name}** — ₹{price} ⭐{rating}")
    lines.append("\nWould you like more details on any of these?")
    return "\n".join(lines)