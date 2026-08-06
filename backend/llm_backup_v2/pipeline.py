"""
Main AI Pipeline — 10-Stage Orchestration
===========================================
1. Context Assembly      → build enriched context from message + memory
2. Situation Detection   → detect life events (rule-based + Gemini)
3. Intent Classification → classify user intent (rule-based + Gemini fallback)
4. Constraint Extraction → extract hard/soft constraints (rule-based)
5. Query Planning        → decide retrieval strategy (rule-based)
6. Retrieval             → MongoDB + FAISS (parallel)
7. Merge & Dedup         → combine results
8. Ranking               → multi-signal scoring + diversity
9. Response Generation   → Gemini explanation + fallback
10. Memory Update        → persist session state

WRAPS YOUR EXISTING MODULES:
  - database.py      → MongoDB queries
  - faiss_search.py  → FAISS semantic search
  - merger.py        → result merging
  - llm/client.py    → Gemini API client

MODIFIED FILE — Replace backend/llm/pipeline.py
"""

import asyncio
import logging
import time

from .context import assemble_context, EnrichedContext
from .situation import detect_situation
from .intent import classify_intent
from .extractor import extract_constraints
from .query_planner import plan_retrieval
from .ranker import rank_products
from .responder import generate_response
from .memory import get_session, update_after_response

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# RETRIEVAL WRAPPERS
# These wrap YOUR existing database.py and faiss_search.py.
# Update the function calls to match your actual APIs.
# ─────────────────────────────────────────────────────────

async def _run_sync(func, *args, **kwargs):
    """Run a sync function in the executor."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: func(*args, **kwargs))


async def _retrieve_mongodb(ctx: EnrichedContext, db_module) -> list[dict]:
    """Query MongoDB using planned filters. Wraps your database.py."""
    try:
        filters = ctx.mongo_filters
        if not filters and ctx.retrieval_strategy == "semantic":
            return []

        # Build MongoDB query dict
        query = {}

        if filters.get("category"):
            query["category"] = {"$regex": f"^{filters['category']}$", "$options": "i"}

        price_q = {}
        if filters.get("price_max"):
            price_q["$lte"] = filters["price_max"]
        if filters.get("price_min"):
            price_q["$gte"] = filters["price_min"]
        if price_q:
            query["price"] = price_q

        if filters.get("brands_include"):
            brands = filters["brands_include"]
            query["brand"] = {"$regex": "|".join(brands), "$options": "i"}

        if filters.get("brands_exclude"):
            query["brand"] = {"$nin": filters["brands_exclude"]}

        if filters.get("tags"):
            query["tags"] = {"$in": filters["tags"]}

        # ── Call YOUR database.py ──
        # Try multiple common function signatures:
        results = []
        if hasattr(db_module, "collection"):
            cursor = db_module.collection.find(query).limit(50)
            if hasattr(cursor, "to_list"):
                results = await cursor.to_list(length=50)
            else:
                results = list(cursor)
        elif hasattr(db_module, "get_collection"):
            coll = db_module.get_collection()
            cursor = coll.find(query).limit(50)
            if hasattr(cursor, "to_list"):
                results = await cursor.to_list(length=50)
            else:
                results = list(cursor)
        elif hasattr(db_module, "search"):
            r = db_module.search(ctx.raw_message, filters)
            results = await r if asyncio.iscoroutine(r) else r

        if not isinstance(results, list):
            results = list(results) if results else []

        for r in results:
            r["_source"] = "mongodb"
            if "_id" in r:
                r["_id"] = str(r["_id"])

        logger.info(f"MongoDB: {len(results)} results")
        return results

    except Exception as e:
        logger.error(f"MongoDB retrieval failed: {e}")
        return []


async def _retrieve_faiss(ctx: EnrichedContext, faiss_module) -> list[dict]:
    """Query FAISS. Wraps your faiss_search.py."""
    try:
        query = ctx.faiss_query
        if not query:
            return []

        top_k = 30

        results = []
        if hasattr(faiss_module, "search"):
            r = faiss_module.search(query, top_k=top_k)
            results = await r if asyncio.iscoroutine(r) else r
        elif hasattr(faiss_module, "faiss_search"):
            r = faiss_module.faiss_search(query, top_k=top_k)
            results = await r if asyncio.iscoroutine(r) else r
        elif hasattr(faiss_module, "semantic_search"):
            r = faiss_module.semantic_search([query], top_k=top_k, category_filter=ctx.hard_constraints.get('category'))
            results = await r if asyncio.iscoroutine(r) else r

        if not isinstance(results, list):
            results = list(results) if results else []

        for r in results:
            r["_source"] = "faiss"
            if "_id" in r:
                r["_id"] = str(r["_id"])

        logger.info(f"FAISS: {len(results)} results for query: '{query[:60]}...'")
        return results

    except Exception as e:
        logger.error(f"FAISS retrieval failed: {e}")
        return []


async def _retrieve_situational(ctx: EnrichedContext, faiss_module) -> list[dict]:
    """For situational queries: run one FAISS search per implied need."""
    all_results = []
    queries = ctx.search_queries or ctx.implied_needs[:8]

    for need in queries:
        try:
            results = []
            if hasattr(faiss_module, "search"):
                r = faiss_module.search(need, top_k=5)
                results = await r if asyncio.iscoroutine(r) else r
            elif hasattr(faiss_module, "faiss_search"):
                r = faiss_module.faiss_search(need, top_k=5)
                results = await r if asyncio.iscoroutine(r) else r
            elif hasattr(faiss_module, "semantic_search"):
                r = faiss_module.semantic_search([need], top_k=5)
                results = await r if asyncio.iscoroutine(r) else r

            if not isinstance(results, list):
                results = list(results) if results else []

            for r in results:
                r["_source"] = "faiss"
                r["_search_need"] = need
                if "_id" in r:
                    r["_id"] = str(r["_id"])
            all_results.extend(results)

        except Exception as e:
            logger.warning(f"FAISS search for '{need}' failed: {e}")

    logger.info(f"Situational: {len(queries)} queries → {len(all_results)} results")
    return all_results


# ─────────────────────────────────────────────────────────
# MERGE & DEDUP
# ─────────────────────────────────────────────────────────

def _merge_results(mongo: list[dict], faiss: list[dict]) -> list[dict]:
    """Merge and dedup. Products in both sources get confidence boost."""
    seen = {}
    merged = []

    def _key(p):
        pid = str(p.get("_id", ""))
        name = (p.get("name") or p.get("Name") or p.get("product_name") or "").lower().strip()
        return pid if pid else name

    for p in mongo:
        k = _key(p)
        if k and k not in seen:
            seen[k] = p
            merged.append(p)

    for p in faiss:
        k = _key(p)
        if k and k in seen:
            seen[k]["_source"] = "both"
            if p.get("_similarity", 0) > seen[k].get("_similarity", 0):
                seen[k]["_similarity"] = p["_similarity"]
        elif k:
            seen[k] = p
            merged.append(p)

    return merged


# ─────────────────────────────────────────────────────────
# COMPARISON HANDLER
# ─────────────────────────────────────────────────────────

async def _handle_comparison(ctx: EnrichedContext, db_module) -> list[dict]:
    """Find specific products for COMPARE intent."""
    products = []
    for name in ctx.comparison_products:
        try:
            query = {
                "$or": [
                    {"name": {"$regex": name, "$options": "i"}},
                    {"product_name": {"$regex": name, "$options": "i"}},
                    {"Name": {"$regex": name, "$options": "i"}},
                ]
            }
            result = None
            if hasattr(db_module, "collection"):
                result = db_module.collection.find_one(query)
            elif hasattr(db_module, "get_collection"):
                result = db_module.get_collection().find_one(query)

            if result:
                result["_id"] = str(result["_id"])
                result["_source"] = "mongodb"
                products.append(result)
        except Exception as e:
            logger.warning(f"Compare lookup failed for '{name}': {e}")

    return products


# ─────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────

async def run_pipeline(
    message: str,
    session_id: str,
    gemini_client=None,
    db_module=None,
    faiss_module=None,
    merger_module=None,
) -> dict:
    """
    Run the full 10-stage pipeline.

    Returns:
      {response, products, intent, situation, implied_needs,
       gemini_calls, fallback_used, fallback_tier, processing_time_ms}

    NEVER raises exceptions. NEVER returns empty without explanation.
    """
    start = time.time()

    try:
        # ── 1. Context Assembly ──
        session_mem = get_session(session_id)
        ctx = assemble_context(message, session_id, session_mem)

        # ── 2. Situation Detection ──
        ctx = await detect_situation(ctx, gemini_client)

        # ── 3. Intent Classification ──
        ctx = await classify_intent(ctx, gemini_client)

        # ── 4. Constraint Extraction ──
        ctx = await extract_constraints(ctx, gemini_client)

        # ── 5. Query Planning ──
        ctx = plan_retrieval(ctx)

        # ── 6. Retrieval ──
        if ctx.retrieval_strategy == "none":
            pass  # CHITCHAT — skip retrieval

        elif ctx.intent == "COMPARE" and ctx.comparison_products and db_module:
            ctx.ranked_results = await _handle_comparison(ctx, db_module)

        else:
            mongo_results = []
            faiss_results = []

            # Situational multi-query
            if ctx.situation and ctx.implied_needs and ctx.retrieval_strategy == "semantic" and faiss_module:
                faiss_results = await _retrieve_situational(ctx, faiss_module)
                if db_module:
                    mongo_results = await _retrieve_mongodb(ctx, db_module)

            else:
                # Standard parallel retrieval
                tasks = []
                task_names = []

                if db_module:
                    tasks.append(_retrieve_mongodb(ctx, db_module))
                    task_names.append("mongo")
                if faiss_module:
                    tasks.append(_retrieve_faiss(ctx, faiss_module))
                    task_names.append("faiss")

                if tasks:
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                    for i, r in enumerate(results):
                        if isinstance(r, Exception):
                            logger.error(f"{task_names[i]} failed: {r}")
                        elif task_names[i] == "mongo":
                            mongo_results = r
                        elif task_names[i] == "faiss":
                            faiss_results = r

            ctx.raw_mongo_results = mongo_results
            ctx.raw_faiss_results = faiss_results

            # ── 7. Merge ──
            if merger_module and hasattr(merger_module, "merge"):
                ctx.merged_results = merger_module.merge(mongo_results, faiss_results)
            else:
                ctx.merged_results = _merge_results(mongo_results, faiss_results)

            # ── 8. Ranking ──
            ctx.ranked_results = rank_products(ctx.merged_results, ctx)

        # ── 9. Response Generation ──
        ctx = await generate_response(ctx, gemini_client)

        # ── 10. Memory Update ──
        update_after_response(
            session_id=session_id,
            user_message=message,
            response_text=ctx.response_text,
            intent=ctx.intent,
            situation=ctx.situation,
            situation_confidence=ctx.situation_confidence,
            primary_category=ctx.primary_category,
            implied_categories=ctx.implied_categories,
            implied_needs=ctx.implied_needs,
            products_shown=ctx.ranked_results,
            budget_ceiling=ctx.budget_ceiling,
            budget_signal=ctx.budget_signal,
            soft_preferences=ctx.soft_preferences,
            brand_preferences=ctx.brand_preferences,
            brand_exclusions=ctx.brand_exclusions,
            categories_explored=ctx.categories_explored + (
                [ctx.hard_constraints["category"]] if ctx.hard_constraints.get("category") else []
            ),
        )

    except Exception as e:
        logger.critical(f"Pipeline failure: {e}", exc_info=True)
        ctx = EnrichedContext(raw_message=message, session_id=session_id)
        ctx.response_text = (
            "I'm having a small hiccup, but I'm still here! "
            "Could you try rephrasing what you're looking for?"
        )
        ctx.fallback_used = True
        ctx.fallback_tier = 3

    # ── Build API response ──
    elapsed_ms = int((time.time() - start) * 1000)

    clean_products = []
    for p in (ctx.ranked_results or []):
        clean = {k: v for k, v in p.items() if not k.startswith("_")}
        clean_products.append(clean)

    return {
        "response": ctx.response_text,
        "products": clean_products,
        "intent": ctx.intent,
        "situation": ctx.situation,
        "implied_needs": ctx.implied_needs[:10],
        "gemini_calls": ctx.gemini_calls,
        "fallback_used": ctx.fallback_used,
        "fallback_tier": ctx.fallback_tier,
        "processing_time_ms": elapsed_ms,
        "session_id": session_id,
    }
