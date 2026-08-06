import abc
from typing import Optional

class BaseLLMProvider(abc.ABC):
    def __init__(self, name: str, api_key: str):
        self.name = name
        self.api_key = api_key

    @abc.abstractmethod
    def generate(
        self,
        system: str,
        user_message: str,
        history: list[dict] | None = None,
        max_tokens: int = 1000,
        temperature: float = 0.7,
    ) -> Optional[str]:
        """
        Generate a completion from the LLM provider.
        Should return None on failure so the orchestrator can fall back.
        """
        pass
