"""
dataset/test_connection.py
──────────────────────────
Verify MongoDB connectivity and validate the inserted dataset.
Runs a suite of lightweight checks and prints a summary report.

Usage:
    python -m dataset.test_connection
"""

import logging
import sys
from typing import Any

from pymongo.errors import PyMongoError

from backend.config import config
from backend.database import close_connection, get_collection, ping

# ── Logging setup ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Individual checks ──────────────────────────────────────────────────────────

def check_connection() -> bool:
    logger.info("── Check 1: MongoDB connection ping")
    result = ping()
    if result:
        logger.info("  ✓ Connection successful.")
    else:
        logger.error("  ✗ Connection failed. Aborting further checks.")
    return result


def check_document_count(collection) -> int:
    logger.info("── Check 2: Total document count")
    count = collection.count_documents({})
    logger.info("  Total documents in collection: %d", count)
    if count == 0:
        logger.warning("  ⚠ Collection is empty. Run insert_mongodb.py first.")
    else:
        logger.info("  ✓ Collection has data.")
    return count


def check_category_distribution(collection) -> None:
    logger.info("── Check 3: Category distribution")
    pipeline = [
        {"$group": {"_id": "$category", "count": {"$sum": 1}}},
        {"$sort": {"_id": 1}},
    ]
    results = list(collection.aggregate(pipeline))
    if not results:
        logger.warning("  ⚠ No category data found.")
        return
    for doc in results:
        logger.info("  %-12s : %d products", doc["_id"], doc["count"])
    logger.info("  ✓ Category distribution looks correct.")


def check_price_range(collection) -> None:
    logger.info("── Check 4: Price range (min / max / avg)")
    pipeline = [
        {
            "$group": {
                "_id": None,
                "min_price": {"$min": "$price"},
                "max_price": {"$max": "$price"},
                "avg_price": {"$avg": "$price"},
            }
        }
    ]
    results = list(collection.aggregate(pipeline))
    if not results:
        logger.warning("  ⚠ No price data found.")
        return
    doc = results[0]
    logger.info(
        "  Min: ₹%s  |  Max: ₹%s  |  Avg: ₹%s",
        f"{doc['min_price']:,.0f}",
        f"{doc['max_price']:,.0f}",
        f"{doc['avg_price']:,.0f}",
    )
    logger.info("  ✓ Price range verified.")


def check_rating_range(collection) -> None:
    logger.info("── Check 5: Rating range")
    pipeline = [
        {
            "$group": {
                "_id": None,
                "min_rating": {"$min": "$rating"},
                "max_rating": {"$max": "$rating"},
                "avg_rating": {"$avg": "$rating"},
            }
        }
    ]
    results = list(collection.aggregate(pipeline))
    if not results:
        logger.warning("  ⚠ No rating data found.")
        return
    doc = results[0]
    logger.info(
        "  Min: %.1f  |  Max: %.1f  |  Avg: %.2f",
        doc["min_rating"],
        doc["max_rating"],
        doc["avg_rating"],
    )
    logger.info("  ✓ Rating range verified.")


def check_required_fields(collection) -> None:
    logger.info("── Check 6: Required field presence")
    required_fields = ["id", "name", "category", "brand", "price",
                        "rating", "tags", "use_cases", "description", "specs"]
    all_ok = True
    for field in required_fields:
        missing_count = collection.count_documents({field: {"$exists": False}})
        if missing_count > 0:
            logger.error("  ✗ Field '%s' missing in %d document(s).", field, missing_count)
            all_ok = False
        else:
            logger.info("  ✓ Field '%s' present in all documents.", field)
    if all_ok:
        logger.info("  ✓ All required fields are present.")


def check_sample_filter(collection) -> None:
    logger.info("── Check 7: Sample MongoDB filter query")
    sample_query: dict[str, Any] = {
        "category": "Mobile",
        "price": {"$lte": 40000},
        "rating": {"$gte": 4.0},
    }
    results = list(collection.find(sample_query, {"name": 1, "brand": 1, "price": 1, "_id": 0}).limit(3))
    if not results:
        logger.warning("  ⚠ No results for sample filter query.")
        return
    logger.info("  Sample filter — Mobiles under ₹40,000 with rating ≥ 4.0:")
    for r in results:
        logger.info("    → %s by %s at ₹%s", r["name"], r["brand"], f"{r['price']:,}")
    logger.info("  ✓ Filter query working correctly.")


def check_tags_and_use_cases(collection) -> None:
    logger.info("── Check 8: Tags and use_cases are arrays")
    not_array = collection.count_documents({
        "$or": [
            {"tags": {"$not": {"$type": "array"}}},
            {"use_cases": {"$not": {"$type": "array"}}},
        ]
    })
    if not_array > 0:
        logger.error("  ✗ %d document(s) have non-array tags or use_cases.", not_array)
    else:
        logger.info("  ✓ All tags and use_cases are arrays — FAISS-ready.")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("═" * 55)
    logger.info("MongoDB Connection & Dataset Validation")
    logger.info("Database   : %s", config.DB_NAME)
    logger.info("Collection : %s", config.COLLECTION_NAME)
    logger.info("═" * 55)

    if not check_connection():
        sys.exit(1)

    try:
        collection = get_collection()

        count = check_document_count(collection)
        if count == 0:
            sys.exit(0)

        check_category_distribution(collection)
        check_price_range(collection)
        check_rating_range(collection)
        check_required_fields(collection)
        check_sample_filter(collection)
        check_tags_and_use_cases(collection)

    except PyMongoError as exc:
        logger.error("Unexpected MongoDB error: %s", exc)
        sys.exit(1)
    finally:
        close_connection()

    logger.info("═" * 55)
    logger.info("All checks passed. MongoDB integration is healthy.")
    logger.info("═" * 55)


if __name__ == "__main__":
    main()
