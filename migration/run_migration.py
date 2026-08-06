import os
import sys
import json
import shutil
import logging
import subprocess
from pymongo import MongoClient
import faiss
import pickle

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("migration")

OLD_DATASET = "dataset/products.json"
BACKUP_DATASET = "dataset/products_backup.json"


def run_step_1_backup():
    logger.info("=== TASK 1: Backup Existing Dataset ===")
    if not os.path.exists(OLD_DATASET):
        logger.error(f"File {OLD_DATASET} not found!")
        sys.exit(1)
    
    if os.path.exists(BACKUP_DATASET):
        logger.warning(f"Backup {BACKUP_DATASET} already exists, not overwriting to be safe.")
    else:
        shutil.copy2(OLD_DATASET, BACKUP_DATASET)
        logger.info(f"Backup created at {BACKUP_DATASET}")


def run_step_4_mongo_migration(expected_count):
    logger.info("=== TASK 4: MongoDB Migration ===")
    # Load config dynamically since it might change
    sys.path.insert(0, os.path.abspath("."))
    from backend.config import config
    
    import certifi
    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    try:
        db = client.get_default_database()
    except Exception:
        db = client.get_database(config.DB_NAME)
    collection = db.get_collection(config.COLLECTION_NAME)

    logger.info("Backing up current MongoDB to migration/mongo_backup.json")
    old_docs = list(collection.find({}, {"_id": 0}))
    with open("migration/mongo_backup.json", "w", encoding='utf-8') as f:
        json.dump(old_docs, f)
    
    logger.info("Deleting existing documents...")
    collection.delete_many({})
    
    with open(OLD_DATASET, 'r', encoding='utf-8') as f:
        new_docs = json.load(f)
        
    logger.info("Inserting new documents...")
    if new_docs:
        collection.insert_many(new_docs)
    
    count = collection.count_documents({})
    if count != expected_count:
        logger.error(f"MongoDB count ({count}) does not match expected ({expected_count})!")
        logger.error("ROLLING BACK MongoDB...")
        collection.delete_many({})
        if old_docs:
            collection.insert_many(old_docs)
        sys.exit(1)
    
    logger.info(f"MongoDB Migration Successful. {count} records inserted.")

def run_step_5_rebuild_faiss(expected_count):
    logger.info("=== TASK 5: Rebuild FAISS ===")
    res = subprocess.run([sys.executable, "-m", "backend.faiss_indexer", "--force"], capture_output=True, text=True)
    if res.returncode != 0:
        logger.error(f"FAISS rebuild failed! \n{res.stderr}\n{res.stdout}")
        sys.exit(1)
    logger.info("FAISS Rebuild script exited successfully.")
    
    logger.info("=== TASK 6: Validation (FAISS count) ===")
    index = faiss.read_index("faiss_index/products.index")
    vector_count = index.ntotal
    if vector_count != expected_count:
        logger.error(f"FAISS vector count ({vector_count}) does not match expected ({expected_count})!")
        sys.exit(1)
    logger.info(f"FAISS count ({vector_count}) matches MongoDB count.")

def main():
    logger.info("Starting Full Migration...")

    try:
        # Step 1 - Backup
        run_step_1_backup()

        # Step 2 - Validate products.json
        logger.info("=== TASK 2: Validate Production Dataset ===")

        with open(OLD_DATASET, "r", encoding="utf-8") as f:
            data = json.load(f)

        ids = set()
        names = set()

        for i, p in enumerate(data):
            if "id" not in p or "name" not in p or "category" not in p:
                logger.error(f"Missing required fields at index {i}")
                sys.exit(1)

            if p["id"] in ids:
                logger.error(f"Duplicate ID found: {p['id']}")
                sys.exit(1)

            if p["name"] in names:
                logger.error(f"Duplicate Name found: {p['name']}")
                sys.exit(1)

            ids.add(p["id"])
            names.add(p["name"])

        count = len(data)
        logger.info(f"Validation passed. {count} products found.")

        # Step 4 - MongoDB Migration
        run_step_4_mongo_migration(count)

        # Step 5 - Rebuild FAISS
        run_step_5_rebuild_faiss(count)

        # Step 6 - Smoke Tests
        logger.info("=== TASK 7: Smoke Tests ===")

        with open("migration/smoke_tests.py", "w", encoding="utf-8") as f:
            f.write("""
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
""")

        res = subprocess.run(
            [sys.executable, "migration/smoke_tests.py"],
            capture_output=True,
            text=True
        )

        if res.returncode != 0:
            logger.error(f"Smoke tests failed!\n{res.stderr}\n{res.stdout}")
            sys.exit(1)

        logger.info("Smoke Tests Passed:")
        logger.info(res.stdout)

        logger.info("MIGRATION COMPLETED SUCCESSFULLY.")

    except Exception as e:
        logger.error(f"Migration aborted due to error: {e}")

        if os.path.exists(BACKUP_DATASET):
            logger.info("Restoring backup dataset...")
            shutil.copy2(BACKUP_DATASET, OLD_DATASET)

        sys.exit(1)
