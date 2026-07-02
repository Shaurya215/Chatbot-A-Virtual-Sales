"""
backend/faiss_search.py
UPDATED - Phase 8

Semantic FAISS retrieval. Phase 8 changes:
    - Configurable top_k and a minimum-similarity (max-distance) threshold,
      so weak semantic matches don't pollute the final result set.
    - Dedup by product_id directly in this module (previously only handled
      in merger.py, causing redundant work downstream).

INTEGRATION NOTE: _embed() must use the SAME embedding function/model that
built faiss_index/index.faiss in faiss_indexer.py. The import below assumes
a function `embed_text(text: str) -> np.ndarray` exists there - rename the
import if your actual function is called something else.
"""

import logging
import pickle
from pathlib import Path

import faiss
import numpy as np

logger = logging.getLogger("faiss_search")

INDEX_PATH = Path("faiss_index/products.index")
METADATA_PATH = Path("faiss_index/products_meta.pkl")

TOP_K = 15
# L2 distance threshold - tune against your embedding model; lower is stricter.
MAX_DISTANCE = 1.2

_index = None
_metadata: list[dict] = []


def _load() -> None:
    global _index, _metadata
    if _index is not None:
        return
    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        logger.warning("faiss_search: index or metadata file missing, semantic search disabled")
        return
    _index = faiss.read_index(str(INDEX_PATH))
    with open(METADATA_PATH, "rb") as f:
        _metadata = pickle.load(f)


def _embed(keywords: list[str]) -> "np.ndarray | None":
    if not keywords:
        return None
    # FIX: Changed from relative to absolute import; also guarded for missing module
    try:
        from backend.faiss_indexer import embed_text
    except ImportError:
        try:
            from faiss_indexer import embed_text
        except ImportError:
            logger.error("faiss_indexer not found — update this import to match your project")
            return None
    return embed_text(" ".join(keywords))


def semantic_search(keywords: list[str], top_k: int = TOP_K, category_filter: str | None = None) -> list[dict]:
    _load()
    if _index is None or not keywords:
        return []

    query_vector = _embed(keywords)
    if query_vector is None:
        return []

    distances, indices = _index.search(np.array([query_vector], dtype="float32"), top_k)

    seen_ids = set()
    results = []
    
    cat_filter_lower = category_filter.lower() if category_filter else None

    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(_metadata):
            continue
        if dist > MAX_DISTANCE:
            continue
            
        product = _metadata[idx]
        if cat_filter_lower:
            prod_cat = product.get("category", "").lower()
            if prod_cat != cat_filter_lower:
                continue
        pid = product.get("id")
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        product_with_score = dict(product)
        product_with_score["_faiss_distance"] = float(dist)
        results.append(product_with_score)

    return results

def is_loaded() -> bool:
    return _index is not None

def load_faiss_index() -> None:
    _load()

def unload_faiss_index() -> None:
    global _index, _metadata
    _index = None
    _metadata = []