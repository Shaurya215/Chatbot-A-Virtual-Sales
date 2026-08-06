"""
backend/qdrant_indexer.py
─────────────────────────
Build a Qdrant collection from all products in MongoDB.
Embeds each product using sentence-transformers and saves
it to a local file-based Qdrant instance in the `qdrant_data` directory.

Usage:
    python -m backend.qdrant_indexer
    python -m backend.qdrant_indexer --force   # recreate collection even if it exists
"""

import argparse
import logging
import sys
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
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

QDRANT_PATH      = "qdrant_data"
COLLECTION_NAME  = "products"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"   # 384-dim, fast, accurate enough for products
BATCH_SIZE       = 64                   # sentences per encoding batch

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

def embed_text(text: str) -> list[float]:
    """Lazily load the model and embed a single query text."""
    global _model_instance
    if _model_instance is None:
        _model_instance = SentenceTransformer(EMBEDDING_MODEL)
    # Return as list of floats for Qdrant
    embedding = _model_instance.encode([text], convert_to_numpy=True, normalize_embeddings=True)
    return embedding[0].tolist()


# ── Fetch from MongoDB ─────────────────────────────────────────────────────────

def fetch_all_products() -> list[dict]:
    """Load all products from MongoDB, stripping the internal _id field."""
    collection = get_collection()
    docs = list(collection.find({}, {"_id": 0}))
    logger.info("Fetched %d products from MongoDB.", len(docs))
    return docs


# ── Qdrant Upload ──────────────────────────────────────────────────────────────

def build_and_upload_qdrant(
    products: list[dict],
    model: SentenceTransformer,
    force: bool = False
) -> None:
    client = QdrantClient(path=QDRANT_PATH)
    
    # Create collection if it doesn't exist, or if force=True
    collections = client.get_collections().collections
    exists = any(c.name == COLLECTION_NAME for c in collections)
    
    if exists and not force:
        logger.info("Collection '%s' already exists. Use --force to rebuild.", COLLECTION_NAME)
        return
        
    if exists and force:
        logger.info("Deleting existing collection '%s' (--force).", COLLECTION_NAME)
        client.delete_collection(collection_name=COLLECTION_NAME)
        
    # Get vector size dynamically
    dim = model.get_sentence_embedding_dimension()
    
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    logger.info("Created Qdrant collection '%s' (dim=%d, distance=COSINE).", COLLECTION_NAME, dim)

    # Prepare batches
    texts = [build_embedding_text(p) for p in products]
    logger.info("Encoding %d product texts in batches of %d...", len(texts), BATCH_SIZE)

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    
    # Upload points
    points = []
    for idx, (product, embedding) in enumerate(zip(products, embeddings)):
        # Ensure we have a string/UUID format for Qdrant point ID
        # Since product might not have a reliable string UUID ID in all cases, we can use a hash or generated UUID
        # We will use product['id'] if available, else a generated one. Qdrant requires UUID string or unsigned integer.
        p_id = str(uuid.uuid5(uuid.NAMESPACE_OID, str(product.get("id", idx))))
        
        payload = {
            "id":          product.get("id"),
            "name":        product.get("name"),
            "category":    product.get("category"),
            "brand":       product.get("brand"),
            "price":       product.get("price"),
            "rating":      product.get("rating"),
            "tags":        product.get("tags", []),
            "use_cases":   product.get("use_cases", []),
            "description": product.get("description"),
            "specs":       product.get("specs", {}),
            # Optional additional fields from original data
            "color":       product.get("color"),
            "product_type": product.get("product_type"),
            "stock":       product.get("stock")
        }
        
        points.append(
            PointStruct(
                id=p_id,
                vector=embedding.tolist(),
                payload=payload
            )
        )
        
    logger.info("Uploading %d points to Qdrant...", len(points))
    client.upload_points(collection_name=COLLECTION_NAME, points=points)
    logger.info("Successfully uploaded %d points.", len(points))


# ── Main ───────────────────────────────────────────────────────────────────────

def main(force: bool = False) -> None:
    logger.info("═" * 55)
    logger.info("Qdrant Index Builder")
    logger.info("═" * 55)

    client = QdrantClient(path=QDRANT_PATH)
    collections = client.get_collections().collections
    if any(c.name == COLLECTION_NAME for c in collections) and not force:
        logger.info("Index already exists. Use --force to rebuild.")
        return

    # 1. MongoDB connection
    logger.info("Step 1/4 — Pinging MongoDB...")
    if not ping():
        logger.error("Cannot reach MongoDB. Check .env MONGO_URI.")
        sys.exit(1)

    # 2. Load products
    logger.info("Step 2/4 — Fetching products from MongoDB...")
    try:
        products = fetch_all_products()
    except PyMongoError as exc:
        logger.error("MongoDB fetch failed: %s", exc)
        sys.exit(1)

    if not products:
        logger.error("No products found in MongoDB. Run insert_mongodb.py first.")
        sys.exit(1)

    # 3. Load model
    logger.info("Step 3/4 — Loading sentence-transformer model: %s", EMBEDDING_MODEL)
    model = SentenceTransformer(EMBEDDING_MODEL)

    # 4. Embed & Upload
    logger.info("Step 4/4 — Embedding and uploading products to Qdrant...")
    build_and_upload_qdrant(products, model, force=force)

    close_connection()
    logger.info("═" * 55)
    logger.info("Qdrant index is ready.")
    logger.info("═" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Qdrant index from MongoDB products.")
    parser.add_argument("--force", action="store_true", help="Rebuild collection even if it exists.")
    args = parser.parse_args()
    main(force=args.force)
