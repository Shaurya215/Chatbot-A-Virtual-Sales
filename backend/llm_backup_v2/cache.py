"""
backend/llm/cache.py
NEW FILE - Phase 8

Thread-safe, TTL-based in-memory cache used to avoid repeated LLM calls
and repeated DB/FAISS lookups for identical or near-identical queries.

Two cache instances are exposed:
    - extraction_cache: caches intent+entity extraction results for an
      exact normalized message (same phrasing repeats a lot across users).
    - query_cache: caches the final pipeline response for an exact
      (normalized_message, relevant_filters) key.
"""

import hashlib
import json
import threading
import time
from typing import Any, Optional


class TTLCache:
    def __init__(self, ttl_seconds: int = 600, max_size: int = 2000):
        self._ttl = ttl_seconds
        self._max_size = max_size
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def make_key(*parts: Any) -> str:
        raw = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                return None
            expires_at, value = entry
            if time.time() > expires_at:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if len(self._store) >= self._max_size:
                oldest_key = min(self._store, key=lambda k: self._store[k][0])
                self._store.pop(oldest_key, None)
            self._store[key] = (time.time() + self._ttl, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict:
        with self._lock:
            return {"size": len(self._store), "ttl_seconds": self._ttl}


# Shared cache instances used across the pipeline.
extraction_cache = TTLCache(ttl_seconds=1800, max_size=5000)   # intent + entities
query_cache = TTLCache(ttl_seconds=300, max_size=2000)         # full pipeline responses


def normalize_message(message: str) -> str:
    """Lowercase + collapse whitespace so 'Show me  Nike shoes' and
    'show me nike shoes' hit the same cache entry."""
    return " ".join(message.strip().lower().split())
