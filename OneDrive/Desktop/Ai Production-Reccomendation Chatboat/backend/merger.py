def merge_and_rerank(mongo_results: list[dict], faiss_results: list[dict], category: str | None = None, min_price: float | None = None, max_price: float | None = None, min_rating: float | None = None, brand: str | None = None, top_k: int = 10) -> list[dict]:
    seen = set()
    merged = []
    for p in mongo_results + faiss_results:
        pid = p.get("_id") or p.get("name")
        if not pid or pid in seen:
            continue
        seen.add(pid)
        if category and p.get("category", "").lower() != category.lower():
            continue
        if min_price is not None and (p.get("price") or 0) < min_price:
            continue
        if max_price is not None and (p.get("price") or float("inf")) > max_price:
            continue
        if min_rating is not None and (p.get("rating") or 0) < min_rating:
            continue
        if brand and brand.lower() not in p.get("brand", "").lower():
            continue
        merged.append(p)
    return sorted(merged, key=lambda x: (-(x.get("rating") or 0), x.get("price") or float("inf")))[:top_k]