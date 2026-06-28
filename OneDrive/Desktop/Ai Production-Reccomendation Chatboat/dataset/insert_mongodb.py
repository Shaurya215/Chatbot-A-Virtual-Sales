"""
dataset/insert_mongodb.py
─────────────────────────
Load products.json and insert all documents into MongoDB.
Skips insertion if the collection already contains data.

Usage:
    python -m dataset.insert_mongodb
    python -m dataset.insert_mongodb --force   # drop and re-insert
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from pymongo.errors import BulkWriteError, PyMongoError

from backend.database import close_connection, ensure_indexes, get_collection, ping

# ── Logging setup ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────

DATASET_DIR = Path(__file__).parent
PRODUCTS_FILE = DATASET_DIR / "products.json"


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_products(filepath: Path) -> list[dict]:
    """Read and return the products list from a JSON file."""
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {filepath}\n"
            "Make sure products.json is inside the dataset/ folder."
        )

    logger.info("Reading dataset from: %s", filepath)
    with filepath.open(encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("products.json must be a JSON array at the top level.")

    logger.info("Loaded %d products from file.", len(data))
    return data


def collection_is_populated(collection) -> bool:
    """Return True if the collection already has at least one document."""
    count = collection.estimated_document_count()
    if count > 0:
        logger.info("Collection already contains %d documents.", count)
        return True
    return False


def drop_collection(collection) -> None:
    """Drop all documents from the collection."""
    collection.drop()
    logger.warning("Collection dropped.")


def insert_products(products: list[dict], force: bool = False) -> None:
    """
    Insert products into MongoDB.

    Parameters
    ----------
    products : list of product dicts loaded from JSON
    force    : if True, drop existing data before inserting
    """
    collection = get_collection()

    if not force and collection_is_populated(collection):
        logger.info(
            "Skipping insertion — data already exists. "
            "Run with --force to drop and re-insert."
        )
        return

    if force:
        drop_collection(collection)

    logger.info("Inserting %d products...", len(products))

    try:
        result = collection.insert_many(products, ordered=False)
        logger.info(
            "Insertion complete. Inserted: %d / %d documents.",
            len(result.inserted_ids),
            len(products),
        )

    except BulkWriteError as exc:
        write_errors = exc.details.get("writeErrors", [])
        logger.error(
            "Bulk write completed with %d error(s). "
            "Successfully inserted: %d documents.",
            len(write_errors),
            exc.details.get("nInserted", 0),
        )
        for err in write_errors[:5]:          # log first 5 errors only
            logger.error("  Write error: %s", err.get("errmsg"))

    except PyMongoError as exc:
        logger.error("Insertion failed: %s", exc)
        raise


def main(force: bool = False) -> None:
    logger.info("═" * 55)
    logger.info("MongoDB Product Insertion Script")
    logger.info("═" * 55)

    # 1. Verify connection
    logger.info("Step 1/4 — Pinging MongoDB...")
    if not ping():
        logger.error("Cannot reach MongoDB. Check MONGO_URI in your .env file.")
        sys.exit(1)

    # 2. Load dataset
    logger.info("Step 2/4 — Loading dataset...")
    try:
        products = load_products(PRODUCTS_FILE)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    # 3. Insert
    logger.info("Step 3/4 — Inserting products (force=%s)...", force)
    try:
        insert_products(products, force=force)
    except PyMongoError:
        sys.exit(1)

    # 4. Create indexes
    logger.info("Step 4/4 — Ensuring indexes...")
    try:
        ensure_indexes()
    except PyMongoError as exc:
        logger.error("Index creation failed: %s", exc)
        sys.exit(1)

    logger.info("═" * 55)
    logger.info("All done. MongoDB is ready.")
    logger.info("═" * 55)

    close_connection()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Insert products.json into MongoDB."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Drop existing collection before inserting.",
    )
    args = parser.parse_args()
    main(force=args.force)
