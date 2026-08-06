import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, model_validator
from pymongo.errors import PyMongoError

from backend.database import get_collection

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Request / Response schemas ─────────────────────────────────────────────────

class SearchRequest(BaseModel):
    category:  Optional[str]   = Field(None, description="Product category (Audio & Wearables, Office & Stationery, Home & Kitchen, Travel & Luggage, Beauty & Skincare, Accessories)")
    brand:     Optional[str]   = Field(None, description="Brand name (case-insensitive partial match)")
    min_price: Optional[float] = Field(None, ge=0, description="Minimum price in ₹")
    max_price: Optional[float] = Field(None, ge=0, description="Maximum price in ₹")
    min_rating: Optional[float] = Field(None, ge=0, le=5, description="Minimum product rating (0–5)")
    limit:     int             = Field(10, ge=1, le=50, description="Max results to return (1–50)")
    skip:      int             = Field(0,  ge=0,        description="Number of results to skip (pagination)")

    @model_validator(mode="after")
    def validate_price_range(self) -> "SearchRequest":
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price must be less than or equal to max_price.")
        return self


class ProductOut(BaseModel):
    id:          str
    name:        str
    category:    str
    brand:       str
    price:       float
    rating:      float
    tags:        list[str]
    use_cases:   list[str]
    description: str
    specs:       dict


class SearchResponse(BaseModel):
    success:  bool
    total:    int
    returned: int
    skip:     int
    limit:    int
    filters:  dict
    products: list[ProductOut]


# ── Query builder ──────────────────────────────────────────────────────────────

def build_mongo_query(req: SearchRequest) -> dict:
    """
    Translate SearchRequest fields into a MongoDB filter document.
    Only fields that are provided (not None) are included in the query.
    """
    query: dict = {}

    if req.category:
        # Exact match, case-insensitive
        query["category"] = {"$regex": f"^{req.category.strip()}$", "$options": "i"}

    if req.brand:
        # Partial match, case-insensitive
        query["brand"] = {"$regex": req.brand.strip(), "$options": "i"}

    price_filter: dict = {}
    if req.min_price is not None:
        price_filter["$gte"] = req.min_price
    if req.max_price is not None:
        price_filter["$lte"] = req.max_price
    if price_filter:
        query["price"] = price_filter

    if req.min_rating is not None:
        query["rating"] = {"$gte": req.min_rating}

    return query


def serialize_product(doc: dict) -> dict:
    """Remove MongoDB's internal _id field and return a clean dict."""
    doc.pop("_id", None)
    return doc


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/search", response_model=SearchResponse, summary="Search products with filters")
async def search_products(req: SearchRequest):
    """
    Search products in MongoDB using optional filters:
    - **category**: Audio & Wearables | Office & Stationery | Home & Kitchen | Travel & Luggage | Beauty & Skincare | Accessories
    - **brand**: partial, case-insensitive match
    - **min_price / max_price**: price range in ₹
    - **min_rating**: minimum star rating (0–5)
    - **limit / skip**: pagination controls
    """
    query = build_mongo_query(req)
    logger.info("Search request — query: %s  limit: %d  skip: %d", query, req.limit, req.skip)

    try:
        collection = get_collection()

        total = collection.count_documents(query)
        cursor = (
            collection
            .find(query)
            .sort("rating", -1)          # highest-rated first
            .skip(req.skip)
            .limit(req.limit)
        )
        products = [serialize_product(doc) for doc in cursor]

    except PyMongoError as exc:
        logger.error("MongoDB error during search: %s", exc)
        raise HTTPException(status_code=503, detail="Database query failed. Please try again.")

    logger.info("Search complete — matched: %d  returned: %d", total, len(products))

    return SearchResponse(
        success=True,
        total=total,
        returned=len(products),
        skip=req.skip,
        limit=req.limit,
        filters={
            "category":   req.category,
            "brand":      req.brand,
            "min_price":  req.min_price,
            "max_price":  req.max_price,
            "min_rating": req.min_rating,
        },
        products=products,
    )


@router.get("/search", response_model=SearchResponse, summary="Search products via query params")
async def search_products_get(
    category:   Optional[str]   = Query(None, description="Category filter"),
    brand:      Optional[str]   = Query(None, description="Brand filter"),
    min_price:  Optional[float] = Query(None, ge=0, description="Min price in ₹"),
    max_price:  Optional[float] = Query(None, ge=0, description="Max price in ₹"),
    min_rating: Optional[float] = Query(None, ge=0, le=5, description="Min rating"),
    limit:      int             = Query(10, ge=1, le=50, description="Max results"),
    skip:       int             = Query(0,  ge=0,        description="Pagination offset"),
):
    """
    GET version of the search endpoint — useful for quick browser/curl testing.
    Accepts the same filters as POST /search via query parameters.
    """
    req = SearchRequest(
        category=category,
        brand=brand,
        min_price=min_price,
        max_price=max_price,
        min_rating=min_rating,
        limit=limit,
        skip=skip,
    )
    return await search_products(req)


@router.get("/categories", summary="List all available categories")
async def list_categories():
    """Return distinct product categories present in the database."""
    try:
        collection = get_collection()
        categories = collection.distinct("category")
    except PyMongoError as exc:
        logger.error("Failed to fetch categories: %s", exc)
        raise HTTPException(status_code=503, detail="Database query failed.")

    return {"success": True, "categories": sorted(categories)}


@router.get("/brands", summary="List brands, optionally filtered by category")
async def list_brands(category: Optional[str] = Query(None, description="Filter brands by category")):
    """Return distinct brand names, optionally scoped to a category."""
    query: dict = {}
    if category:
        query["category"] = {"$regex": f"^{category.strip()}$", "$options": "i"}

    try:
        collection = get_collection()
        brands = collection.distinct("brand", query)
    except PyMongoError as exc:
        logger.error("Failed to fetch brands: %s", exc)
        raise HTTPException(status_code=503, detail="Database query failed.")

    return {"success": True, "category": category, "brands": sorted(brands)}
