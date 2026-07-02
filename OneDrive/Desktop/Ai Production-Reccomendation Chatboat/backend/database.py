"""
backend/database.py
UPDATED - Phase 8

MongoDB retrieval logic. Phase 8 changes:
    - Dynamic filter builder from extracted entities (replaces ad-hoc
      query construction scattered across the old code).
    - Exact product-name match is tried FIRST and returned immediately
      when found, before falling back to a broader category/keyword search.
    - Basic relevance ranking (rating desc, then price asc) applied to every
      result set, so downstream merging gets a consistent ordering.

ASSUMPTION: this uses a synchronous pymongo client (`db.products`). If your
existing codebase uses Motor (async), wrap the .find() calls with
`await collection.find(...).to_list(length=...)` instead.
"""

import logging
import os
import re
from typing import Any

from pymongo import MongoClient

logger = logging.getLogger("database")

from backend.config import config

MONGO_URI = config.MONGO_URI
client = MongoClient(MONGO_URI) if MONGO_URI else None

try:
    db = client.get_default_database() if client else None
except Exception:
    db = client.get_database(config.DB_NAME) if client else None

products_collection = db.get_collection(config.COLLECTION_NAME) if db is not None else None

def ping() -> bool:
    if client is None:
        return False
    try:
        client.admin.command('ping')
        return True
    except Exception as e:
        logger.error("Ping failed: %s", e)
        return False

def close_connection() -> None:
    if client is not None:
        client.close()

def ensure_indexes() -> None:
    if products_collection is not None:
        try:
            products_collection.create_index("id", unique=True)
            products_collection.create_index("name")
            products_collection.create_index("category")
            products_collection.create_index("brand")
        except Exception as e:
            logger.warning("Failed to ensure indexes: %s", e)

def get_collection():
    return products_collection

EXACT_MATCH_LIMIT = 5
BROAD_MATCH_LIMIT = 20


def _escape_regex(text: str) -> str:
    return re.escape(text.strip())


def build_filter(entities: dict[str, Any]) -> dict:
    """Builds a MongoDB filter dict from extracted entities. Only adds a
    clause when the corresponding field is actually present, so a query
    is never over-constrained by fields the user didn't mention."""
    mongo_filter: dict[str, Any] = {}

    if entities.get("category"):
        mongo_filter["category"] = {"$regex": _escape_regex(entities["category"]), "$options": "i"}

    if entities.get("brand"):
        mongo_filter["brand"] = {"$regex": _escape_regex(entities["brand"]), "$options": "i"}

    if entities.get("color"):
        mongo_filter["color"] = {"$regex": _escape_regex(entities["color"]), "$options": "i"}

    price_filter: dict[str, float] = {}
    if entities.get("min_price") is not None:
        price_filter["$gte"] = entities["min_price"]
    if entities.get("max_price") is not None:
        price_filter["$lte"] = entities["max_price"]
    if price_filter:
        mongo_filter["price"] = price_filter

    if entities.get("min_rating") is not None:
        mongo_filter["rating"] = {"$gte": entities["min_rating"]}

    specs = entities.get("specifications") or []
    if specs:
        mongo_filter["specs"] = {
            "$elemMatch": {"$regex": "|".join(_escape_regex(s) for s in specs), "$options": "i"}
        }

    return mongo_filter


def _rank(results: list[dict]) -> list[dict]:
    return sorted(
        results,
        key=lambda p: (-(p.get("rating") or 0), p.get("price") or float("inf")),
    )


def search_by_exact_names(product_names: list[str]) -> list[dict]:
    """Used for COMPARE intent and direct 'do you have the X' queries - tries
    an exact (case-insensitive) name match before anything else."""
    if products_collection is None or not product_names:
        return []

    # FIX: Removed strict ^ $ anchors — partial/substring match so "Galaxy S24"
    # matches a query of "s24" or "samsung s24" after fuzzy preprocessing.
    name_clauses = [
        {"name": {"$regex": _escape_regex(n), "$options": "i"}} for n in product_names
    ]
    cursor = products_collection.find({"$or": name_clauses}).limit(EXACT_MATCH_LIMIT * len(product_names))
    return list(cursor)


def search_products(entities: dict[str, Any]) -> list[dict]:
    """
    Main retrieval entry point. Order of precedence:
        1. Exact product-name match (if product_names were extracted).
        2. Dynamic structured filter (category/brand/price/rating/color/specs).
    Always returns a ranked list, never raises - an empty list just means
    "let FAISS / the responder's fallback text handle it".
    """
    if products_collection is None:
        logger.error("search_products: MongoDB is not configured")
        return []

    product_names = entities.get("product_names") or []
    keywords = entities.get("keywords")
    if keywords and isinstance(keywords, str) and keywords not in product_names:
        product_names.append(keywords.strip())

    if product_names:
        exact = search_by_exact_names(product_names)
        if exact:
            return _rank(exact)

    mongo_filter = build_filter(entities)
    if not mongo_filter:
        logger.info("search_products: empty filter, relying entirely on semantic search")
        return []

    try:
        cursor = products_collection.find(mongo_filter).limit(BROAD_MATCH_LIMIT)
        return _rank(list(cursor))
    except Exception:
        logger.exception("search_products: query failed for filter=%s", mongo_filter)
        return []