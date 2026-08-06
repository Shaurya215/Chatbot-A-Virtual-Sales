"""
rebuild_dataset.py — Safe dataset rebuild for the AI Shopping Chatbot

Steps:
1. Connect to MongoDB
2. Backup current collection to a JSON file
3. Clear the collection
4. Insert merged_products.json (500 real products, all categories)
5. Flush Redis session data
6. Print instructions to rebuild FAISS index

Run from project root:
    python rebuild_dataset.py
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Setup path ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import config
from pymongo import MongoClient
import certifi

# ── Config ─────────────────────────────────────────────────────────────────────
MERGED_DATASET  = PROJECT_ROOT / "dataset" / "merged_products.json"
BACKUP_DIR      = PROJECT_ROOT / "dataset"
COLLECTION_NAME = config.COLLECTION_NAME

def main():
    print("=" * 60)
    print("AI Shopping Chatbot — Dataset Rebuild")
    print("=" * 60)

    # ── Connect ────────────────────────────────────────────────────────────────
    print("\n[1/5] Connecting to MongoDB...")
    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    try:
        client.admin.command("ping")
        print("     ✓ Connected")
    except Exception as e:
        print(f"     ✗ Connection failed: {e}")
        sys.exit(1)

    db = client.get_default_database()
    col = db[COLLECTION_NAME]

    # ── Backup ─────────────────────────────────────────────────────────────────
    print("\n[2/5] Backing up current MongoDB collection...")
    existing = list(col.find({}, {"_id": 0}))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"products_mongo_backup_{ts}.json"
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    print(f"     ✓ Backed up {len(existing)} products → {backup_path.name}")

    # ── Clear ──────────────────────────────────────────────────────────────────
    print("\n[3/5] Clearing current collection...")
    result = col.delete_many({})
    print(f"     ✓ Deleted {result.deleted_count} documents")

    # ── Load merged dataset ────────────────────────────────────────────────────
    print("\n[4/5] Loading merged_products.json...")
    if not MERGED_DATASET.exists():
        print(f"     ✗ File not found: {MERGED_DATASET}")
        sys.exit(1)

    with open(MERGED_DATASET, "r", encoding="utf-8") as f:
        products = json.load(f)

    print(f"     ✓ Loaded {len(products)} products from dataset")

    # Show category breakdown
    from collections import Counter
    cats = Counter(p.get("category", "Unknown") for p in products)
    print("     Category breakdown:")
    for cat, count in sorted(cats.items()):
        print(f"       • {cat}: {count}")

    # ── Insert ─────────────────────────────────────────────────────────────────
    print(f"\n[4b/5] Inserting {len(products)} products into MongoDB...")
    BATCH_SIZE = 100
    total_inserted = 0
    for i in range(0, len(products), BATCH_SIZE):
        batch = products[i:i + BATCH_SIZE]
        # Remove _id if present (avoid duplicate key errors)
        for p in batch:
            p.pop("_id", None)
        col.insert_many(batch, ordered=False)
        total_inserted += len(batch)
        print(f"     Inserted {total_inserted}/{len(products)}...", end="\r")

    print(f"     ✓ Inserted {total_inserted} products         ")

    # Ensure indexes
    print("\n[4c/5] Creating MongoDB indexes...")
    col.create_index("id", unique=True, background=True)
    col.create_index("name", background=True)
    col.create_index("category", background=True)
    col.create_index("brand", background=True)
    col.create_index("price", background=True)
    col.create_index("rating", background=True)
    print("     ✓ Indexes created")

    # ── Flush Redis ────────────────────────────────────────────────────────────
    print("\n[5/5] Flushing Redis session data...")
    try:
        import redis
        from backend.config import config as cfg
        import os
        from dotenv import load_dotenv
        load_dotenv()
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        r = redis.from_url(redis_url)
        # Only delete session keys, not all data
        session_keys = r.keys("session:*")
        if session_keys:
            r.delete(*session_keys)
            print(f"     ✓ Flushed {len(session_keys)} Redis sessions")
        else:
            print("     ✓ No Redis sessions to flush")
    except Exception as e:
        print(f"     ⚠ Redis flush skipped: {e}")

    print("\n" + "=" * 60)
    print("✅ DATASET REBUILD COMPLETE")
    print("=" * 60)
    print(f"\nMongoDB now contains {total_inserted} products across {len(cats)} categories.")
    print("\nNEXT STEP — Rebuild the FAISS semantic index:")
    print("   python -m backend.faiss_indexer --force")
    print("\nThen restart the backend server.")
    client.close()


if __name__ == "__main__":
    main()
