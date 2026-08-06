"""
backend/qdrant_search.py
────────────────────────
Semantic Qdrant retrieval.
Replaces FAISS vector search with Qdrant vector search.
"""

import logging
from typing import Any
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models

logger = logging.getLogger("qdrant_search")

QDRANT_PATH = "qdrant_data"
COLLECTION_NAME = "products"

TOP_K = 15
MIN_SCORE = 0.5  # Cosine similarity threshold (equivalent to MAX_DISTANCE in old FAISS)

_client: QdrantClient | None = None


def _load() -> None:
    global _client
    if _client is not None:
        return
        
    path = Path(QDRANT_PATH)
    if not path.exists() or not any(path.iterdir()):
        logger.warning("qdrant_search: Qdrant data directory missing or empty, semantic search disabled")
        return
        
    _client = QdrantClient(path=QDRANT_PATH)


def _embed(keywords: list[str]) -> list[float] | None:
    if not keywords:
        return None
    from .qdrant_indexer import embed_text  # Reuses embedding logic from indexer
    return embed_text(" ".join(keywords))


def semantic_search(keywords: list[str], top_k: int = TOP_K, category_filter: str | None = None) -> list[dict]:
    _load()
    if _client is None or not keywords:
        return []

    query_vector = _embed(keywords)
    if query_vector is None:
        return []

    # Apply category filter
    query_filter = None
    if category_filter:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=category_filter)
                )
            ]
        )

    # Note: Qdrant matches are exact case-sensitive by default, so if category casing doesn't match perfectly
    # we might get 0 results. If we need case-insensitive, we might need a different Qdrant setup (e.g. Text index).
    # Since the previous FAISS implementation manually iterated and did `.lower()` check, 
    # we can just fetch extra and filter in-memory if exact match is an issue, 
    # but let's try pushing it to Qdrant if possible, or fall back to retrieving and filtering.
    # To mimic FAISS exactly and prevent category case issues, we'll fetch extra and filter manually if category_filter is provided.
    
    fetch_k = top_k * 3 if category_filter else top_k

    try:
        search_result = _client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            query_filter=None,  # We'll filter in-memory to match exact FAISS behavior regarding `.lower()`
            limit=fetch_k,
            score_threshold=MIN_SCORE
        )
    except Exception as exc:
        logger.error("qdrant_search: Search failed: %s", exc)
        return []

    results = []
    seen_ids = set()
    cat_filter_lower = category_filter.lower() if category_filter else None

    for hit in search_result:
        product = hit.payload
        if not product:
            continue
            
        if cat_filter_lower:
            prod_cat = product.get("category", "").lower()
            if prod_cat != cat_filter_lower:
                continue

        pid = product.get("id")
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        
        # Add Qdrant score to payload (cosine similarity, 1.0 is identical)
        product_with_score = dict(product)
        product_with_score["_qdrant_score"] = hit.score
        
        results.append(product_with_score)
        
        if len(results) >= top_k:
            break

    return results


def is_loaded() -> bool:
    if _client is not None:
        return True
    path = Path(QDRANT_PATH)
    return path.exists() and any(path.iterdir())


def load_qdrant_index() -> None:
    _load()


def unload_qdrant_index() -> None:
    global _client
    if _client:
        _client.close()
        _client = None
