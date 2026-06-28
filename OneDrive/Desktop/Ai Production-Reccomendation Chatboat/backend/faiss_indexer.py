"""
backend/faiss_indexer.py
─────────────────────────
Build a FAISS index from all products in MongoDB.
Embeds each product using sentence-transformers and saves:
  - faiss_index/products.index   → FAISS binary index
  - faiss_index/products_meta.pkl → product metadata (id, name, category, etc.)

Usage:
    python -m backend.faiss_indexer
    python -m backend.faiss_indexer --force   # rebuild even if index exists
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pymongo.errors import PyMongoError

from backend.database import get_collection, ping, close_connection

# ── Logging ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths & constants ──────────────────────────────────────────────────────────

INDEX_DIR        = Path("faiss_index")
INDEX_FILE       = INDEX_DIR / "products.index"
META_FILE        = INDEX_DIR / "products_meta.pkl"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"   # 384-dim, fast, accurate enough for products
BATCH_SIZE       = 64                    # sentences per encoding batch


# ── Text builder ───────────────────────────────────────────────────────────────

def build_embedding_text(product: dict) -> str:
    """
    Concatenate the richest semantic fields of a product into a single string
    that will be embedded by the sentence-transformer.
    Field order: name > category > brand > use_cases > tags > description
    """
    tags      = " ".join(product.get("tags", []))
    use_cases = " ".join(product.get("use_cases", []))
    desc      = product.get("description", "")

    return (
        f"{product.get('name', '')} "
        f"{product.get('category', '')} "
        f"{product.get('brand', '')} "
        f"{use_cases} "
        f"{tags} "
        f"{desc}"
    ).strip()


# ── Standalone Embedding (for querying) ────────────────────────────────────────

_model_instance = None

def embed_text(text: str) -> np.ndarray:
    """Lazily load the model and embed a single query text."""
    global _model_instance
    if _model_instance is None:
        _model_instance = SentenceTransformer(EMBEDDING_MODEL)
    embedding = _model_instance.encode([text], convert_to_numpy=True)
    return embedding[0].astype(np.float32)


# ── Fetch from MongoDB ─────────────────────────────────────────────────────────

def fetch_all_products() -> list[dict]:
    """Load all products from MongoDB, stripping the internal _id field."""
    collection = get_collection()
    docs = list(collection.find({}, {"_id": 0}))
    logger.info("Fetched %d products from MongoDB.", len(docs))
    return docs


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_products(
    products: list[dict],
    model: SentenceTransformer,
) -> np.ndarray:
    """
    Encode all products in batches.
    Returns float32 numpy array of shape (n_products, embedding_dim).
    """
    texts = [build_embedding_text(p) for p in products]
    logger.info("Encoding %d product texts in batches of %d...", len(texts), BATCH_SIZE)

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,   # cosine similarity via inner product
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


# ── Build FAISS index ──────────────────────────────────────────────────────────

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a flat inner-product index (equivalent to cosine similarity
    when embeddings are L2-normalised).
    IndexFlatIP is exact — no approximation — fine for up to ~100k products.
    """
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    logger.info("FAISS index built: %d vectors, dim=%d", index.ntotal, dim)
    return index


# ── Persist ────────────────────────────────────────────────────────────────────

def save_index(index: faiss.IndexFlatIP, products: list[dict]) -> None:
    """Save the FAISS index and product metadata to disk."""
    INDEX_DIR.mkdir(exist_ok=True)

    faiss.write_index(index, str(INDEX_FILE))
    logger.info("FAISS index saved → %s", INDEX_FILE)

    # Store only the fields needed at search time to keep the pickle small
    meta = [
        {
            "id":          p.get("id"),
            "name":        p.get("name"),
            "category":    p.get("category"),
            "brand":       p.get("brand"),
            "price":       p.get("price"),
            "rating":      p.get("rating"),
            "tags":        p.get("tags", []),
            "use_cases":   p.get("use_cases", []),
            "description": p.get("description"),
            "specs":       p.get("specs", {}),
        }
        for p in products
    ]
    with META_FILE.open("wb") as f:
        pickle.dump(meta, f)
    logger.info("Product metadata saved → %s  (%d records)", META_FILE, len(meta))


# ── Main ───────────────────────────────────────────────────────────────────────

def main(force: bool = False) -> None:
    logger.info("═" * 55)
    logger.info("FAISS Index Builder")
    logger.info("═" * 55)

    if INDEX_FILE.exists() and META_FILE.exists() and not force:
        logger.info("Index already exists. Use --force to rebuild.")
        return

    # 1. MongoDB connection
    logger.info("Step 1/5 — Pinging MongoDB...")
    if not ping():
        logger.error("Cannot reach MongoDB. Check .env MONGO_URI.")
        sys.exit(1)

    # 2. Load products
    logger.info("Step 2/5 — Fetching products from MongoDB...")
    try:
        products = fetch_all_products()
    except PyMongoError as exc:
        logger.error("MongoDB fetch failed: %s", exc)
        sys.exit(1)

    if not products:
        logger.error("No products found in MongoDB. Run insert_mongodb.py first.")
        sys.exit(1)

    # 3. Load model
    logger.info("Step 3/5 — Loading sentence-transformer model: %s", EMBEDDING_MODEL)
    model = SentenceTransformer(EMBEDDING_MODEL)

    # 4. Embed
    logger.info("Step 4/5 — Embedding products...")
    embeddings = embed_products(products, model)

    # 5. Build + save index
    logger.info("Step 5/5 — Building and saving FAISS index...")
    index = build_faiss_index(embeddings)
    save_index(index, products)

    close_connection()
    logger.info("═" * 55)
    logger.info("FAISS index is ready.")
    logger.info("═" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS index from MongoDB products.")
    parser.add_argument("--force", action="store_true", help="Rebuild index even if it exists.")
    args = parser.parse_args()
    main(force=args.force)