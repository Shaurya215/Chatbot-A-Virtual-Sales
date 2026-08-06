import logging
import time
from typing import Optional

from google import genai
from google.genai import types
from backend.llm.providers.base import BaseLLMProvider

logger = logging.getLogger(__name__)

class GeminiProvider(BaseLLMProvider):
    def __init__(self, name: str, api_key: str):
        super().__init__(name, api_key)
        self.model = "gemini-2.5-flash"
        self.max_retries = 1
        self.timeout_s = 15

    def _get_client(self) -> Optional[genai.Client]:
        if not self.api_key:
            return None
        return genai.Client(api_key=self.api_key)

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

        for attempt in range(1, self.max_retries + 2):
            try:
                client = self._get_client()
                if not client:
                    return None

                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        client.models.generate_content,
                        model=self.model,
                        contents=contents,
                        config=config,
                    )
                    try:
                        response = future.result(timeout=self.timeout_s)
                    except concurrent.futures.TimeoutError:
                        logger.error(f"{self.name} Timeout after {self.timeout_s}s (attempt {attempt})")
                        if attempt <= self.max_retries:
                            continue
                        return None

                text = response.text
                logger.debug(f"{self.name} Success — attempt {attempt}")
                return text

            except Exception as exc:
                error_str = str(exc).lower()

                if "429" in error_str or "quota" in error_str or "resource_exhausted" in error_str:
                    logger.error(f"{self.name} Rate Limited/Quota Hit: {exc} (attempt {attempt})")
                elif "401" in error_str or "403" in error_str or "permission_denied" in error_str:
                    logger.error(f"{self.name} Auth Error: {exc} (attempt {attempt})")
                else:
                    logger.error(f"{self.name} Error: {exc} (attempt {attempt})")

                if attempt <= self.max_retries:
                    time.sleep(1) # Short backoff before 1 retry
                    continue
                return None

        return None
