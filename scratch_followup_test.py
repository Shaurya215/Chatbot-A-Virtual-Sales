import asyncio
import logging
import sys

from backend.llm.pipeline import run_pipeline
from backend.llm.memory import memory

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(message)s")

async def test_follow_up():
    session_id = memory.create_session()
    
    print("--- User: Show me some gaming laptops")
    res1 = await run_pipeline("Show me some gaming laptops", session_id)
    print(f"Intent: {res1.intent}, Products: {len(res1.products)}")
    
    print("\n--- User: Under 80k")
    res2 = await run_pipeline("Under 80k", session_id)
    print(f"Intent: {res2.intent}, Products: {len(res2.products)}")
    
    print("\n--- User: Which one has 16GB RAM?")
    res3 = await run_pipeline("Which one has 16GB RAM?", session_id)
    print(f"Intent: {res3.intent}, Products: {len(res3.products)}")
    
    print("\n--- User: Cool, add it to cart")
    res4 = await run_pipeline("Cool, add it to cart", session_id)
    print(f"Intent: {res4.intent}, Response: {res4.response[:50]}")

if __name__ == "__main__":
    asyncio.run(test_follow_up())
