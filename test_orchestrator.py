import os
from dotenv import load_dotenv

# We won't load from .env so the keys are completely empty, forcing all 3 to fail.
# Or we can just let it read the environment and see what it does.
from backend.llm.client import chat_completion

if __name__ == "__main__":
    print("Testing Orchestrator...")
    res = chat_completion("test system", "test message")
    print(f"Final Response: {res}")
