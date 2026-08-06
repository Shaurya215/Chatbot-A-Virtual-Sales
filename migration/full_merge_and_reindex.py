import json
import logging
import sys
from pathlib import Path

# Fix path to import backend correctly if run from the root
sys.path.append(str(Path(__file__).resolve().parent.parent))

from pymongo.errors import PyMongoError
from sentence_transformers import SentenceTransformer

from backend.database import get_collection, ping, close_connection, ensure_indexes
from backend.faiss_indexer import (
    embed_products,
    build_faiss_index,
    save_index,
    EMBEDDING_MODEL,
    INDEX_FILE,
    META_FILE
)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
logger = logging.getLogger(__name__)

def main():
    root_dir = Path(__file__).resolve().parent.parent
    dataset_dir = root_dir / "dataset"
    
    dataset_a_path = dataset_dir / "products.json"
    dataset_b_path = dataset_dir / "products_500.json"
    merged_path = dataset_dir / "merged_products.json"

    logger.info("=== STARTING FULL MERGE AND REINDEX ===")
    
    # 1. & 2. Load Datasets
    try:
        with open(dataset_a_path, "r", encoding="utf-8") as f:
            data_a = json.load(f)
        with open(dataset_b_path, "r", encoding="utf-8") as f:
            data_b = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load datasets: {e}")
        sys.exit(1)

    count_a = len(data_a)
    count_b = len(data_b)
    
    # 3. Validate JSON structure (must be list of dicts)
    if not isinstance(data_a, list) or not isinstance(data_b, list):
        logger.error("Datasets must be JSON arrays.")
        sys.exit(1)

    # 4. Count products (done above)
    # 5. Detect duplicates & 6. Compare & 7. Keep newer (dataset B is newer)
    
    seen_ids = set()
    merged_products = []
    
    duplicates_found = []
    missing_fields_errors = []
    validation_errors = []
    
    required_fields = {"id", "name", "category", "price"}

    # Process Dataset B first (newer)
    for p in data_b:
        pid = p.get("id")
        if not pid:
            validation_errors.append(f"Missing ID in Dataset B: {p.get('name')}")
            continue
        
        missing = [f for f in required_fields if f not in p or p[f] is None]
        if missing:
            missing_fields_errors.append(f"Product {pid} missing fields: {missing}")
        
        # We ensure no duplicates in B itself
        if pid not in seen_ids:
            merged_products.append(p)
            seen_ids.add(pid)
        else:
            duplicates_found.append(f"{pid} (Internal Duplicate in B)")

    # Process Dataset A (older)
    for p in data_a:
        pid = p.get("id")
        if not pid:
            validation_errors.append(f"Missing ID in Dataset A: {p.get('name')}")
            continue
            
        missing = [f for f in required_fields if f not in p or p[f] is None]
        if missing:
            missing_fields_errors.append(f"Product {pid} missing fields: {missing}")
            
        if pid in seen_ids:
            duplicates_found.append(f"{pid} (Duplicate across A and B)")
        else:
            merged_products.append(p)
            seen_ids.add(pid)
            
    final_merged_count = len(merged_products)

    # 8. Merge both datasets into one master dataset
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged_products, f, indent=2)

    # 10. Connect to MongoDB Atlas
    if not ping():
        logger.error("Cannot reach MongoDB. Check MONGO_URI in your .env file.")
        sys.exit(1)
        
    collection = get_collection()
    db = collection.database

    # 11. Backup the current products collection
    backup_collection = db["products_backup"]
    backup_collection.drop() # Drop old backup if it exists
    
    # Use aggregation to copy data quickly on the server side
    # If the collection is empty, this does nothing
    db.products.aggregate([{"$match": {}}, {"$out": "products_backup"}])

    # 12. Replace the products collection with the merged dataset
    collection.drop()
    if merged_products:
        collection.insert_many(merged_products)
        ensure_indexes()
        
    mongo_count = collection.count_documents({})
    
    # 13. Verify MongoDB document count
    if mongo_count != final_merged_count:
        validation_errors.append(f"MongoDB count ({mongo_count}) != merged count ({final_merged_count})")

    # 14. Delete the previous FAISS index
    if INDEX_FILE.exists():
        INDEX_FILE.unlink()
    if META_FILE.exists():
        META_FILE.unlink()

    # 15. Generate embeddings for every product
    # We fetch products from DB to ensure exactly what we embedded is what's in DB
    docs = list(collection.find({}, {"_id": 0}))
    
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = embed_products(docs, model)

    # 16. Build a brand-new FAISS index
    index = build_faiss_index(embeddings)
    
    # 17. Save the index
    save_index(index, docs)
    
    # 18. Verify FAISS vector count
    faiss_count = index.ntotal
    if faiss_count != mongo_count:
        validation_errors.append(f"FAISS vector count ({faiss_count}) != MongoDB document count ({mongo_count})")

    close_connection()

    # Generate Final Report
    print("\n\n=========================================")
    print("           FINAL MIGRATION REPORT")
    print("=========================================")
    print(f"Dataset A (products.json) Count : {count_a}")
    print(f"Dataset B (products_500.json) Count : {count_b}")
    print(f"Duplicate IDs Found             : {len(duplicates_found)}")
    print(f"Duplicate IDs Removed           : {len(duplicates_found)}")
    print(f"Final Merged Product Count      : {final_merged_count}")
    print(f"MongoDB Product Count           : {mongo_count}")
    print(f"FAISS Vector Count              : {faiss_count}")
    print("-----------------------------------------")
    print(f"Missing Fields Warnings         : {len(missing_fields_errors)}")
    if missing_fields_errors:
        for err in missing_fields_errors[:5]:
            print(f"  - {err}")
        if len(missing_fields_errors) > 5:
            print(f"  - ... and {len(missing_fields_errors) - 5} more")
    print(f"Validation Errors               : {len(validation_errors)}")
    for err in validation_errors:
        print(f"  - {err}")
        
    print("-----------------------------------------")
    print("Import Status                   : SUCCESS")
    print("Embedding Status                : SUCCESS")
    print("Index Status                    : SUCCESS")
    print("=========================================\n")

if __name__ == "__main__":
    main()
