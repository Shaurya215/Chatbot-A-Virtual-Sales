def merge_and_rerank(mongo_results: list[dict], qdrant_results: list[dict], category: str | None = None, min_price: float | None = None, max_price: float | None = None, min_rating: float | None = None, brand: str | None = None, top_k: int = 10) -> list[dict]:
    def _filter(p: dict) -> bool:
        if category and p.get("category", "").lower() != category.lower(): return False
        if min_price is not None and (p.get("price") or 0) < min_price: return False
        if max_price is not None and (p.get("price") or float("inf")) > max_price: return False
        if min_rating is not None and (p.get("rating") or 0) < min_rating: return False
        if brand and brand.lower() not in p.get("brand", "").lower(): return False
        return True

    # 1. Filter results
    qdrant_filtered = [p for p in qdrant_results if _filter(p)]
    mongo_filtered = [p for p in mongo_results if _filter(p)]
    
    # 2. Sort Mongo results by rating/price as a baseline ranking
    mongo_filtered = sorted(mongo_filtered, key=lambda x: (-(x.get("rating") or 0), x.get("price") or float("inf")))

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    merged_items = {}
    k_rrf = 60
    
    # Process Qdrant (Semantic) ranks
    for rank, p in enumerate(qdrant_filtered):
        pid = p.get("id") or p.get("_id") or p.get("name")
        if not pid: continue
        rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (k_rrf + rank + 1)
        if pid not in merged_items:
            merged_items[pid] = p

    # Process Mongo (Structured) ranks
    for rank, p in enumerate(mongo_filtered):
        pid = p.get("id") or p.get("_id") or p.get("name")
        if not pid: continue
        rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (k_rrf + rank + 1)
        if pid not in merged_items:
            merged_items[pid] = p

    # 4. Sort merged items by RRF score
    merged = [merged_items[pid] for pid in sorted(rrf_scores.keys(), key=lambda pid: rrf_scores[pid], reverse=True)]
    
    return merged[:top_k]