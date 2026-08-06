import logging
import time
from typing import Optional

from groq import Groq
from backend.llm.providers.base import BaseLLMProvider

logger = logging.getLogger(__name__)

class GroqProvider(BaseLLMProvider):
    def __init__(self, name: str, api_key: str):
        super().__init__(name, api_key)
        self.model = "llama-3.3-70b-versatile"
        self.max_retries = 0  # No retries on Groq side; orchestrator handles failover
        self.timeout_s = 15
        
    def _get_client(self) -> Optional[Groq]:
        if not self.api_key:
            return None
        return Groq(api_key=self.api_key)

    def generate(
        self,
        system: str,
        user_message: str,
        history: list[dict] | None = None,
        max_tokens: int = 1000,
        temperature: float = 0.7,
    ) -> Optional[str]:
        if not self.api_key:
            logger.warning(f"{self.name} missing API Key.")
            return None

        history = history or []

        # Groq messages format
        messages = [{"role": "system", "content": system}]
        for turn in history:
            messages.append({"role": turn.get("role", "user"), "content": turn.get("content", "")})
        messages.append({"role": "user", "content": user_message})

        for attempt in range(1, self.max_retries + 2):
            try:
                client = self._get_client()
                if not client:
                    return None

                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        client.chat.completions.create,
                        messages=messages,
                        model=self.model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    try:
                        response = future.result(timeout=self.timeout_s)
                    except concurrent.futures.TimeoutError:
                        logger.error(f"{self.name} Timeout after {self.timeout_s}s (attempt {attempt})")
                        if attempt <= self.max_retries:
                            continue
                        return None

                text = response.choices[0].message.content
                logger.debug(f"{self.name} Success — attempt {attempt}")
                return text

            except Exception as exc:
                error_str = str(exc).lower()
                
                if "429" in error_str or "rate limit" in error_str:
                    logger.error(f"{self.name} Rate Limited: {exc} (attempt {attempt})")
                    raise Exception("RATE_LIMIT_429")
                elif "401" in error_str or "403" in error_str or "auth" in error_str:
                    logger.error(f"{self.name} Auth Error: {exc} (attempt {attempt})")
                else:
                    logger.error(f"{self.name} Error: {exc} (attempt {attempt})")

                if attempt <= self.max_retries:
                    time.sleep(1) # Short backoff before 1 retry
                    continue
                return None

        return None
