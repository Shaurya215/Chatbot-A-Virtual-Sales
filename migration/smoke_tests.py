
import os
import sys
import logging
sys.path.insert(0, os.path.abspath("."))
from backend.faiss_search import semantic_search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("smoke_test")

queries = [
    "iPhone",
    "Gaming Laptop",
    "Nike Shoes",
    "Running Shoes",
    "Goa Trip",
    "Office Laptop",
    "Gym",
    "Wedding Shopping",
    "Camping",
    "Travel Backpack"
]

for q in queries:
    try:
        res = semantic_search(keywords=[q], top_k=3)
        logger.info(f"Query '{q}' returned {len(res)} results.")
    except Exception as e:
        logger.error(f"Query '{q}' failed: {e}")
        sys.exit(1)
logger.info("Smoke tests completed successfully.")
            