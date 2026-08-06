"""
tests/test_pipeline.py
───────────────────────
End-to-end pipeline tests covering all intent types.
Tests run the full pipeline: intent → extract → search → LLM response.

Usage:
    python -m tests.test_pipeline
"""

import asyncio
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Test cases ─────────────────────────────────────────────────────────────────

TEST_CASES = [
    {
        "label":           "Recommend — camera phone with budget",
        "message":         "Suggest a good camera phone under 40000 for photography and Instagram",
        "expected_intent": "RECOMMEND",
    },
    {
        "label":           "Recommend — laptop for engineering",
        "message":         "I need a laptop for computer engineering. I do coding and some ML work.",
        "expected_intent": "RECOMMEND",
    },
    {
        "label":           "Compare — two specific phones",
        "message":         "Compare iPhone 16 Pro and Samsung S25 Ultra",
        "expected_intent": "COMPARE",
    },
    {
        "label":           "Filter — structured category + price",
        "message":         "Show me gaming laptops under 1 lakh",
        "expected_intent": "FILTER",
    },
    {
        "label":           "Lifestyle — gym beginner kit",
        "message":         "I am joining a gym next week. What shoes and clothes should I buy?",
        "expected_intent": "RECOMMEND",
    },
    {
        "label":           "Travel — Goa trip clothing",
        "message":         "Suggest some black shirts for my upcoming Goa trip",
        "expected_intent": "RECOMMEND",
    },
    {
        "label":           "Chitchat — greeting",
        "message":         "Hello! How are you?",
        "expected_intent": "CHITCHAT",
    },
    {
        "label":           "Unclear — vague request",
        "message":         "I want something good",
        "expected_intent": "UNCLEAR",
    },
]


def run_tests() -> None:
    from backend.database import ping
    from backend.faiss_search import load_faiss_index, is_loaded
    from backend.llm.memory import memory
    from backend.llm.pipeline import run_pipeline

    logger.info("═" * 60)
    logger.info("End-to-End Pipeline Tests")
    logger.info("═" * 60)

    # Verify services
    if not ping():
        logger.error("MongoDB not reachable. Aborting.")
        sys.exit(1)

    if not is_loaded():
        try:
            load_faiss_index()
        except FileNotFoundError:
            logger.warning("FAISS index not found — tests run without semantic search.")

    passed = failed = 0

    for i, tc in enumerate(TEST_CASES, 1):
        label   = tc["label"]
        message = tc["message"]
        expected_intent = tc["expected_intent"]

        logger.info("\n── Test %d/%d: %s", i, len(TEST_CASES), label)
        logger.info("Message: %s", message)

        session_id = memory.create_session()

        try:
            result = asyncio.run(run_pipeline(message=message, session_id=session_id))

            intent_ok = result.intent == expected_intent
            has_response = bool(result.response)

            if intent_ok and has_response:
                logger.info("  ✓ Intent: %s  Products: %d  Sources: %s",
                            result.intent, len(result.products), result.sources_used)
                logger.info("  Response preview: %s", result.response[:120])
                passed += 1
            else:
                logger.error("  ✗ Expected intent '%s' but got '%s'", expected_intent, result.intent)
                logger.error("  Response: %s", result.response[:120])
                failed += 1

        except Exception as exc:
            logger.error("  ✗ Pipeline raised exception: %s", exc)
            failed += 1
        finally:
            memory.clear_session(session_id)

    logger.info("\n═" * 60)
    logger.info("Results: %d passed  %d failed  (total: %d)", passed, failed, len(TEST_CASES))
    logger.info("═" * 60)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    run_tests()