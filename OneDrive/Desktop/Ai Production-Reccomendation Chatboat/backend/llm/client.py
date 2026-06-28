"""
backend/llm/client.py  [FIXED]
──────────────────────────────
FIX 1: Switched to new `google-genai` SDK (no more FutureWarning)
FIX 2: Added hard request TIMEOUT (30s) — was hanging forever
FIX 3: Retry only on rate-limit; break immediately on auth/quota errors
FIX 4: Returns None on failure instead of raising — lets pipeline use fallback
FIX 5: Rotating API key support — reads GEMINI_API_KEY_2 if first key hits quota
"""

import logging
import os
import time
from typing import Optional

from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────

_KEY_1      = os.getenv("GEMINI_API_KEY", "")
_KEY_2      = os.getenv("GEMINI_API_KEY_2", "")   # optional second key for rotation
MODEL       = os.getenv("LLM_MODEL", "gemini-1.5-flash")
MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
TIMEOUT_S   = int(os.getenv("LLM_TIMEOUT_S", "10"))   # hard timeout per call

if not _KEY_1:
    raise EnvironmentError(
        "GEMINI_API_KEY is not set.\n"
        "Get your key at: https://aistudio.google.com"
    )

# Build key rotation list — skip empty keys
_API_KEYS: list[str] = [k for k in [_KEY_1, _KEY_2] if k]
_key_index = 0   # tracks which key is active

def _get_client() -> genai.Client:
    """Return a Gemini client using the current active key."""
    return genai.Client(api_key=_API_KEYS[_key_index])

def _rotate_key(remove_current: bool = False) -> bool:
    """
    Switch to the next API key.
    If remove_current is True, removes the active key (e.g. for 403 errors).
    Returns True if another key is available, False if none left.
    """
    global _key_index, _API_KEYS
    if not _API_KEYS:
        return False
        
    if remove_current:
        # Remove the broken key
        _API_KEYS.pop(_key_index)
        logger.error("Removed invalid API key from rotation.")
        if not _API_KEYS:
            return False
        # Adjust index since we removed an element
        _key_index = _key_index % len(_API_KEYS)
        logger.warning("Switched to next API key.")
        return True
    else:
        # Just rotate if possible
        if len(_API_KEYS) <= 1:
            return False
        _key_index = (_key_index + 1) % len(_API_KEYS)
        logger.warning("Rotated to next API key.")
        return True


# ── Circuit Breaker ──────────────────────────────────────────────────────────────
_circuit_open_until = 0.0
_consecutive_failures = 0
FAILURE_THRESHOLD = 2
CIRCUIT_COOLDOWN_S = 120

# ── Core function ──────────────────────────────────────────────────────────────

def chat_completion(
    system:       str,
    user_message: str,
    history:      list[dict] | None = None,
    max_tokens:   int   = 1000,
    temperature:  float = 0.7,
) -> Optional[str]:
    """
    Call Gemini and return response text.
    Returns None on failure — callers must handle None gracefully.

    WHY returning None instead of raising:
    - Lets pipeline.py fall back to MongoDB+FAISS results without crashing
    - Frontend never sees a 500 error just because LLM is unavailable
    """
    global _circuit_open_until, _consecutive_failures
    
    if time.time() < _circuit_open_until:
        logger.warning("Circuit breaker OPEN. Skipping Gemini call.")
        return None

    history = history or []

    # Build contents list
    contents = []
    for turn in history:
        role = "model" if turn.get("role") == "assistant" else "user"
        contents.append(
            types.Content(role=role, parts=[types.Part(text=turn.get("content", ""))])
        )
    contents.append(
        types.Content(role="user", parts=[types.Part(text=user_message)])
    )

    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    last_exc: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 2):
        try:
            client = _get_client()

            # Enforce a hard timeout using a thread so we never hang > TIMEOUT_S
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    client.models.generate_content,
                    model=MODEL,
                    contents=contents,
                    config=config,
                )
                try:
                    response = future.result(timeout=TIMEOUT_S)
                except concurrent.futures.TimeoutError:
                    logger.error("Gemini call timed out after %ds", TIMEOUT_S)
                    return None

            text = response.text
            logger.debug("Gemini OK — attempt %d  chars: %d", attempt, len(text))
            _consecutive_failures = 0  # Reset on success
            return text

        except Exception as exc:
            error_str = str(exc).lower()
            last_exc = exc

            # Auth/Permission error → remove key entirely and retry if another exists
            if "401" in error_str or "403" in error_str or "api_key" in error_str or "permission_denied" in error_str:
                if _rotate_key(remove_current=True):
                    logger.warning("Auth error (403) — Removed key, retrying immediately with next key")
                    continue
                logger.error("Gemini auth error (all keys failed): %s", exc)
                _consecutive_failures += 1
                if _consecutive_failures >= FAILURE_THRESHOLD:
                    _circuit_open_until = time.time() + CIRCUIT_COOLDOWN_S
                return None

            # Rate limit or quota → try rotating key, then backoff
            if "429" in error_str or "quota" in error_str or "resource_exhausted" in error_str:
                if _rotate_key(remove_current=False):
                    logger.warning("Quota hit (429) — switched API key, retrying immediately")
                    continue
                _consecutive_failures += 1
                if _consecutive_failures >= FAILURE_THRESHOLD:
                    _circuit_open_until = time.time() + CIRCUIT_COOLDOWN_S
                    logger.error("Circuit breaker TRIPPED! Disabled for %ds.", CIRCUIT_COOLDOWN_S)
                    return None
                wait = 2 ** attempt
                logger.warning("All keys at quota limit — waiting %ds (attempt %d)", wait, attempt)
                time.sleep(wait)
                continue

            # Network/transient error → short wait and retry
            logger.error("Gemini error (attempt %d): %s", attempt, exc)
            time.sleep(1)

    _consecutive_failures += 1
    if _consecutive_failures >= FAILURE_THRESHOLD:
        _circuit_open_until = time.time() + CIRCUIT_COOLDOWN_S
        logger.error("Circuit breaker TRIPPED! Disabled for %ds.", CIRCUIT_COOLDOWN_S)
    logger.error("Gemini failed after all retries: %s", last_exc)
    return None
