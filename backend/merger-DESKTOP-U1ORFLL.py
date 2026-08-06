def merge_and_rerank(mongo_results: list[dict], faiss_results: list[dict], category: str | None = None, min_price: float | None = None, max_price: float | None = None, min_rating: float | None = None, brand: str | None = None, top_k: int = 10) -> list[dict]:
    seen = set()
    
    def _get_score(p: dict) -> float:
        score = 0.0
        if category and p.get("category", "").lower() == category.lower():
            score += 50
        if brand and brand.lower() in p.get("brand", "").lower():
            score += 30
        if max_price and (p.get("price") or float("inf")) <= max_price:
            score += 20
        # Subtract FAISS distance if present (lower distance is better, usually ~0.1 to 1.5)
        dist = p.get("_faiss_distance", 1.0)
        score -= dist * 20
        return score

    def _filter(p: dict, strict: bool = True) -> bool:
        pid = p.get("_id") or p.get("name")
        if not pid or pid in seen: return False
        if category and p.get("category", "").lower() != category.lower(): return False
        
        if strict:
            if min_price is not None and (p.get("price") or 0) < min_price: return False
            if max_price is not None and (p.get("price") or float("inf")) > max_price: return False
            if min_rating is not None and (p.get("rating") or 0) < min_rating: return False
            if brand and brand.lower() not in p.get("brand", "").lower(): return False
        
        seen.add(pid)
        return True

    merged = []
    
    # Process Mongo results first if they exist (exact matches)
    mongo_strict = [p for p in mongo_results if _filter(p, strict=True)]
    merged.extend(mongo_strict)
    
    # Process FAISS results strictly
    faiss_strict = [p for p in faiss_results if _filter(p, strict=True)]
    merged.extend(faiss_strict)
    
    # 2. If we don't have enough results, relax the filters for FAISS results to find alternatives
    if not merged and faiss_results:
        # Relax filters (drop brand/price constraints)
        faiss_relaxed = [p for p in faiss_results if _filter(p, strict=False)]
        merged.extend(faiss_relaxed)

    # 3. Score and sort the merged results
    for p in merged:
        p["_rerank_score"] = _get_score(p)
        
    merged = sorted(merged, key=lambda x: x["_rerank_score"], reverse=True)
    
    return merged[:top_k]