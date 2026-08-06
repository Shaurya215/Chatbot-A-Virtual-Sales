"""
backend/llm/client.py  [MULTI-LLM ORCHESTRATOR]
─────────────────────────────────────────────────
Provides a unified interface for LLM calls with silent 3-level failover routing.
Level 1: Groq (llama-3.3-70b-versatile) - Key 1
Level 2: Groq (llama-3.3-70b-versatile) - Key 2
Level 3: Gemini (gemini-2.5-flash) - Key 2
"""

import logging
import os
import time
from typing import Optional

from backend.llm.providers.groq_provider import GroqProvider
from backend.llm.providers.gemini import GeminiProvider

logger = logging.getLogger(__name__)

# Initialize providers
_groq1 = GroqProvider(name="Groq Provider 1", api_key=os.getenv("GROQ_API_KEY_1", ""))
_groq2 = GroqProvider(name="Groq Provider 2", api_key=os.getenv("GROQ_API_KEY_2", ""))
_gemini = GeminiProvider(name="Gemini", api_key=os.getenv("GEMINI_API_KEY_2", ""))

# Ordered list of providers for failover routing
_PROVIDERS = [
    _groq1,
    _groq2,
    _gemini
]

_GROQ_COOLDOWN_UNTIL = 0

def chat_completion(
    system:       str,
    user_message: str,
    history:      list[dict] | None = None,
    max_tokens:   int   = 1000,
    temperature:  float = 0.7,
) -> Optional[str]:
    """
    Call LLMs in priority order. Returns response text from the first successful provider.
    Silently falls back on error, timeout, or rate limit.
    Returns None if all providers fail.
    """
    global _GROQ_COOLDOWN_UNTIL
    
    for i, provider in enumerate(_PROVIDERS):
        is_groq = isinstance(provider, GroqProvider)
        is_gemini = isinstance(provider, GeminiProvider)
        
        # 1. Skip if no API key
        if not provider.api_key:
            if is_groq and "1" in provider.name:
                logger.warning("Skipped Groq Provider 1 (no API key)")
            else:
                logger.warning(f"Skipped {provider.name} (no API key)")
            continue
            
        # 3. Check Groq cooldown
        if is_groq and time.time() < _GROQ_COOLDOWN_UNTIL:
            logger.info(f"Skipped {provider.name} (Groq is on cooldown)")
            continue

        logger.info(f"Using {provider.name}")
        
        try:
            response = provider.generate(
                system=system,
                user_message=user_message,
                history=history,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            if response:
                if is_gemini:
                    logger.info("Gemini response returned successfully")
                else:
                    logger.info(f"{provider.name} Success")
                return response
            else:
                logger.warning(f"{provider.name} Failed")
                
                # Check if there is a next provider
                if i + 1 < len(_PROVIDERS):
                    next_name = _PROVIDERS[i + 1].name
                    logger.warning(f"Switching to {next_name}")
                
        except Exception as exc:
            error_str = str(exc).lower()
            if is_groq and ("rate_limit_429" in error_str or "429" in error_str or "rate limit" in error_str):
                # 2. If Groq returns HTTP 429, switch to Gemini immediately + Cooldown
                logger.warning("Groq rate limited -> switching to Gemini")
                _GROQ_COOLDOWN_UNTIL = time.time() + 600  # 10 minutes
                # Since we want to skip remaining Groq providers, we can just continue
                # The loop will skip Groq Provider 2 because of the cooldown check above.
                continue
                
            logger.error(f"{provider.name} Failed with exception: {exc}")
            
            if i + 1 < len(_PROVIDERS):
                next_name = _PROVIDERS[i + 1].name
                logger.warning(f"Switching to {next_name}")
            
    logger.error("All LLM providers failed.")
    return None
