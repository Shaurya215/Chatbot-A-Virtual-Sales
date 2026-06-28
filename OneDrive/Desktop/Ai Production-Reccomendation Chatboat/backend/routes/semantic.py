"""
backend/routes/semantic.py
───────────────────────────
POST /api/v1/semantic-search

Accepts a natural language query, runs FAISS semantic search,
optionally blends with a MongoDB structured filter, reranks,
and returns the merged product list.
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from pymongo.errors import PyMongoError

from backend.database import get_collection
from backend.faiss_search import is_loaded, semantic_search
from backend.merger import merge_and_rerank

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Request / Response schemas ─────────────────────────────────────────────────

class SemanticSearchRequest(BaseModel):
    query:      str            = Field(..., min_length=1, max_length=500, description="Natural language search query")
    category:   Optional[str] = Field(None, description="Optional category filter applied on top of semantic results")
    brand:      Optional[str] = Field(None, description="Optional brand filter")
    min_price:  Optional[float] = Field(None, ge=0, description="Min price in ₹")
    max_price:  Optional[float] = Field(None, ge=0, description="Max price in ₹")
    top_k:      int            = Field(10, ge=1, le=50, description="Number of results to return")
    faiss_only: bool           = Field(False, description="If True, skip MongoDB and return pure FAISS results")


class SemanticSearchResponse(BaseModel):
    success:    bool
    query:      str
    total:      int
    products:   list[dict]
    faiss_only: bool


# ── MongoDB helper ─────────────────────────────────────────────────────────────

def _mongo_filter(req: SemanticSearchRequest) -> list[dict]:
    """Run a lightweight MongoDB filter to get structured results for merging."""
    query: dict = {}

    if req.category:
        query["category"] = {"$regex": f"^{req.category.strip()}$", "$options": "i"}
    if req.brand:
        query["brand"] = {"$regex": req.brand.strip(), "$options": "i"}

    price_filter: dict = {}
    if req.min_price is not None:
        price_filter["$gte"] = req.min_price
    if req.max_price is not None:
        price_filter["$lte"] = req.max_price
    if price_filter:
        query["price"] = price_filter

    collection = get_collection()
    docs = list(collection.find(query, {"_id": 0}).limit(req.top_k * 3))
    return docs


# ── Endpoint ───────────────────────────────────────────────────────────────────

@router.post(
    "/semantic-search",
    response_model=SemanticSearchResponse,
    summary="Natural language product search (FAISS + MongoDB)",
)
async def semantic_search_endpoint(req: SemanticSearchRequest):
    """
    Search products using natural language.

    **Flow:**
    1. FAISS semantic search on the embedded product index
    2. MongoDB structured filter (unless faiss_only=True)
    3. Merge + deduplicate both result sets
    4. Rerank by combined relevance score
    5. Return top_k products

    **Example queries:**
    - `"phone for Instagram reels under 30000"`
    - `"laptop for machine learning"`
    - `"gym shoes for beginners"`
    - `"compare camera phones"`
    """
    if not is_loaded():
        raise HTTPException(
            status_code=503,
            detail="FAISS index is not ready. Run: python -m backend.faiss_indexer",
        )

    # ── FAISS search ───────────────────────────────────────────────────────────
    try:
        faiss_results = semantic_search(
            keywords=[req.query],
            top_k=req.top_k * 3,
        )
    except Exception as exc:
        logger.error("FAISS search error: %s", exc)
        raise HTTPException(status_code=500, detail="Semantic search failed.")

    # ── MongoDB filter (optional blend) ───────────────────────────────────────
    mongo_results: list[dict] = []
    if not req.faiss_only:
        try:
            mongo_results = _mongo_filter(req)
        except PyMongoError as exc:
            logger.warning("MongoDB filter failed (continuing with FAISS only): %s", exc)

    # ── Merge + rerank ─────────────────────────────────────────────────────────
    merged = merge_and_rerank(
        mongo_results=mongo_results,
        faiss_results=faiss_results,
        category=req.category,
        min_price=req.min_price,
        max_price=req.max_price,
        brand=req.brand,
        top_k=req.top_k
    )

    return SemanticSearchResponse(
        success=True,
        query=req.query,
        total=len(merged),
        products=merged,
        faiss_only=req.faiss_only,
    )