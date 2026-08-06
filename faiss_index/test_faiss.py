"""
faiss_index/test_faiss.py
──────────────────────────
Validate the FAISS index and semantic search with sample queries.
Run AFTER building the index with faiss_indexer.py.

Usage:
    python -m faiss_index.test_faiss
"""

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

TEST_QUERIES = [
    # (query_string, optional_category_filter)
    ("best phone for Instagram reels and photography",    "Mobile"),
    ("laptop for machine learning and data science",      "Laptop"),
    ("gym shoes and clothes for beginners",               "Fitness"),
    ("budget gaming headset with surround sound",         "Gaming"),
    ("black casual shirt for Goa beach trip",             "Fashion"),
    ("camera phone under 40000",                          None),
    ("lightweight laptop for college students",           None),
    ("protein supplement for muscle building",            "Fitness"),
    ("wireless gaming mouse for FPS games",               "Gaming"),
    ("smartwatch for running and heart rate tracking",    "Fitness"),
]


def run_tests() -> None:
    from backend.faiss_search import load_faiss_index, semantic_search

    logger.info("═" * 60)
    logger.info("FAISS Semantic Search — Validation Tests")
    logger.info("═" * 60)

    logger.info("Loading FAISS index...")
    try:
        load_faiss_index()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    passed = 0
    for i, (query, category) in enumerate(TEST_QUERIES, 1):
        logger.info("\n── Test %d/%d ──────────────────────────────────────", i, len(TEST_QUERIES))
        logger.info("Query    : %s", query)
        logger.info("Category : %s", category or "None (all categories)")

        results = semantic_search(query=query, top_k=3, category_filter=category)

        if not results:
            logger.warning("  ✗ No results returned.")
            continue

        for rank, product in enumerate(results, 1):
            logger.info(
                "  %d. [%.3f] %-40s | %-8s | ₹%-8s | ⭐ %s",
                rank,
                product.get("similarity_score", 0),
                product.get("name", "")[:40],
                product.get("category", ""),
                f"{product.get('price', 0):,}",
                product.get("rating", ""),
            )

        passed += 1

    logger.info("\n═" * 60)
    logger.info("Tests passed: %d / %d", passed, len(TEST_QUERIES))
    logger.info("═" * 60)


if __name__ == "__main__":
    run_tests()