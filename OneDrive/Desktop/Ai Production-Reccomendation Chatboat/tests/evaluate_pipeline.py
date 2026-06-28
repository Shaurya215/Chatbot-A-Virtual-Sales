"""
tests/evaluate_pipeline.py
NEW FILE - Phase 8

Automated evaluation harness. Runs a labeled set of 50 realistic queries
through the full pipeline and reports:
    - Intent Accuracy
    - Entity Extraction Accuracy (field-level)
    - MongoDB Retrieval Accuracy (expected product appears in results)
    - FAISS Retrieval Accuracy (expected product appears in semantic results)
    - End-to-End Success Rate (no exception + a non-empty reply)
    - Average Response Time

Usage:
    python -m tests.evaluate_pipeline
    python -m tests.evaluate_pipeline --output report.json

IMPORTANT: the EVAL_SET below uses generic, plausible product/brand/category
names. Retrieval-accuracy numbers (Mongo/FAISS) only mean something once you
set `expected_product_id` on the relevant cases to real product_id values
from your seeded dataset (dataset/insert_mongodb.py). Until then those two
metrics will report as None rather than a misleading 0%.
"""

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.database import search_products
from backend.faiss_search import semantic_search
from backend.llm.intent_extractor import classify_and_extract
from backend.llm.pipeline import run_pipeline


@dataclass
class TestCase:
    message: str
    expected_intent: str
    expected_entities: dict[str, Any] = field(default_factory=dict)
    expected_product_id: Optional[str] = None  # set this to enable retrieval-accuracy checks


# ---------------------------------------------------------------------------
# 50 realistic test queries covering greetings, vague queries, recommend,
# filter, and compare intents, plus follow-up-style phrasing.
# ---------------------------------------------------------------------------
EVAL_SET: list[TestCase] = [
    TestCase("hi there", "CHITCHAT"),
    TestCase("hello", "CHITCHAT"),
    TestCase("good morning", "CHITCHAT"),
    TestCase("thanks, that's all", "CHITCHAT"),
    TestCase("ok bye", "CHITCHAT"),
    TestCase("can you help me?", "UNCLEAR"),
    TestCase("show me", "UNCLEAR"),
    TestCase("I'm looking for a gift for my mom", "UNCLEAR"),
    TestCase("any deals today?", "UNCLEAR"),
    TestCase("what categories do you sell", "UNCLEAR"),
    TestCase("can I get a refund", "UNCLEAR"),
    TestCase("what's the weather today", "UNCLEAR"),
    TestCase("I need a laptop", "RECOMMEND", {"category": "laptop"}),
    TestCase("recommend a good blender", "RECOMMEND", {"category": "blender"}),
    TestCase("any Nike shoes?", "RECOMMEND", {"brand": "Nike", "category": "shoes"}),
    TestCase("I need headphones for running", "RECOMMEND",
              {"category": "headphones", "use_case": "running"}),
    TestCase("what laptops do you have with at least 16GB RAM", "RECOMMEND",
              {"category": "laptop", "specifications": ["16GB RAM"]}),
    TestCase("do you have the Dell XPS 13", "RECOMMEND", {"product_names": ["Dell XPS 13"]}),
    TestCase("waterproof jackets for hiking", "RECOMMEND",
              {"category": "jacket", "use_case": "hiking", "specifications": ["waterproof"]}),
    TestCase("what's the best selling smartwatch", "RECOMMEND", {"category": "smartwatch"}),
    TestCase("cheap wireless earbuds", "RECOMMEND", {"category": "earbuds"}),
    TestCase("recommend a laptop for video editing under 1500", "RECOMMEND",
              {"category": "laptop", "use_case": "video editing", "max_price": 1500}),
    TestCase("looking for a yoga mat", "RECOMMEND", {"category": "yoga mat"}),
    TestCase("show me HP printers", "RECOMMEND", {"brand": "HP", "category": "printer"}),
    TestCase("show me Apple Watch options", "RECOMMEND", {"brand": "Apple", "category": "smartwatch"}),
    TestCase("recommend a budget tablet for kids", "RECOMMEND",
              {"category": "tablet", "use_case": "kids"}),
    TestCase("what's a good budget phone with a great camera", "RECOMMEND",
              {"category": "phone", "specifications": ["great camera"]}),
    TestCase("show me running shoes under 100", "FILTER", {"category": "shoes", "max_price": 100}),
    TestCase("I want a phone above 500", "FILTER", {"category": "phone", "min_price": 500}),
    TestCase("looking for a red dress", "FILTER", {"category": "dress", "color": "red"}),
    TestCase("Samsung TVs under 800", "FILTER",
              {"brand": "Samsung", "category": "TV", "max_price": 800}),
    TestCase("show me office chairs rated above 4 stars", "FILTER",
              {"category": "office chair", "min_rating": 4}),
    TestCase("budget gaming mouse under 30", "FILTER",
              {"category": "mouse", "use_case": "gaming", "max_price": 30}),
    TestCase("show me black backpacks under 50 dollars", "FILTER",
              {"category": "backpack", "color": "black", "max_price": 50}),
    TestCase("something under 20 dollars", "FILTER", {"max_price": 20}),
    TestCase("show me 4K monitors over 27 inches", "FILTER",
              {"category": "monitor", "specifications": ["27 inches", "4K"]}),
    TestCase("kitchen blender with at least 4 star rating", "FILTER",
              {"category": "blender", "min_rating": 4}),
    TestCase("I want a blue mechanical keyboard", "FILTER",
              {"category": "keyboard", "color": "blue"}),
    TestCase("I need a desk lamp for my office under 25", "FILTER",
              {"category": "desk lamp", "use_case": "office", "max_price": 25}),
    TestCase("show me green water bottles", "FILTER", {"category": "water bottle", "color": "green"}),
    TestCase("show me sofas rated above 4.5", "FILTER", {"category": "sofa", "min_rating": 4.5}),
    TestCase("any standing desks under 300", "FILTER",
              {"category": "standing desk", "max_price": 300}),
    TestCase("show me white sneakers", "FILTER", {"category": "sneakers", "color": "white"}),
    TestCase("show me coffee makers under 80 with 4+ rating", "FILTER",
              {"category": "coffee maker", "max_price": 80, "min_rating": 4}),
    TestCase("compare iPhone 15 vs Samsung Galaxy S24", "COMPARE",
              {"product_names": ["iPhone 15", "Samsung Galaxy S24"]}),
    TestCase("Sony WH-1000XM5 vs Bose QC45", "COMPARE",
              {"product_names": ["Sony WH-1000XM5", "Bose QC45"]}),
    TestCase("I'm comparing the MacBook Air and MacBook Pro", "COMPARE",
              {"product_names": ["MacBook Air", "MacBook Pro"]}),
    TestCase("which is better, the Echo Dot or the Google Nest Mini", "COMPARE",
              {"product_names": ["Echo Dot", "Google Nest Mini"]}),
    TestCase("Adidas Ultraboost vs Nike Air Zoom", "COMPARE",
              {"product_names": ["Adidas Ultraboost", "Nike Air Zoom"]}),
    TestCase("compare the Dyson V11 and Shark Navigator", "COMPARE",
              {"product_names": ["Dyson V11", "Shark Navigator"]}),
    TestCase("recommend noise cancelling headphones for travel", "RECOMMEND",
              {"category": "headphones", "use_case": "travel", "specifications": ["noise cancelling"]}),
]


def _entity_match_score(expected: dict, actual: dict) -> float:
    """Field-level accuracy: fraction of expected (non-empty) fields the
    extractor got right. Returns 1.0 when there's nothing to check."""
    if not expected:
        return 1.0
    correct = 0
    for key, expected_value in expected.items():
        actual_value = actual.get(key)
        if isinstance(expected_value, list):
            expected_set = {str(v).lower() for v in expected_value}
            actual_set = {str(v).lower() for v in (actual_value or [])}
            if expected_set & actual_set:
                correct += 1
        elif isinstance(expected_value, str):
            if actual_value and str(actual_value).lower() == expected_value.lower():
                correct += 1
        else:
            if actual_value == expected_value:
                correct += 1
    return correct / len(expected)


def run_evaluation() -> dict:
    intent_correct = 0
    entity_scores: list[float] = []
    mongo_hits = mongo_checked = 0
    faiss_hits = faiss_checked = 0
    e2e_success = 0
    response_times: list[float] = []
    failures: list[dict] = []

    for i, case in enumerate(EVAL_SET, start=1):
        t0 = time.perf_counter()
        try:
            extraction = classify_and_extract(case.message, [])
            intent = extraction["intent"]
            entities = extraction["entities"]

            if intent == case.expected_intent:
                intent_correct += 1
            entity_scores.append(_entity_match_score(case.expected_entities, entities))

            if case.expected_product_id:
                mongo_checked += 1
                mongo_results = search_products(entities)
                if any(p.get("product_id") == case.expected_product_id for p in mongo_results):
                    mongo_hits += 1

                faiss_checked += 1
                faiss_results = semantic_search(entities.get("keywords", []))
                if any(p.get("product_id") == case.expected_product_id for p in faiss_results):
                    faiss_hits += 1

            result = run_pipeline(session_id=f"eval-{i}", message=case.message)
            response_times.append(time.perf_counter() - t0)

            if result.get("reply"):
                e2e_success += 1
            else:
                failures.append({"query": case.message, "reason": "empty reply"})

        except Exception as exc:  # noqa: BLE001 - keep evaluating the rest of the set
            response_times.append(time.perf_counter() - t0)
            failures.append({"query": case.message, "reason": str(exc)})

    n = len(EVAL_SET)
    return {
        "total_queries": n,
        "intent_accuracy": round(intent_correct / n, 3),
        "entity_extraction_accuracy": round(statistics.mean(entity_scores), 3) if entity_scores else None,
        "mongo_retrieval_accuracy": round(mongo_hits / mongo_checked, 3) if mongo_checked else None,
        "faiss_retrieval_accuracy": round(faiss_hits / faiss_checked, 3) if faiss_checked else None,
        "end_to_end_success_rate": round(e2e_success / n, 3),
        "avg_response_time_sec": round(statistics.mean(response_times), 3) if response_times else None,
        "failures": failures,
    }


def _print_report(report: dict) -> None:
    print("\n=== Phase 8 Evaluation Report ===")
    print(f"Total queries:               {report['total_queries']}")
    print(f"Intent Accuracy:             {report['intent_accuracy'] * 100:.1f}%")
    if report["entity_extraction_accuracy"] is not None:
        print(f"Entity Extraction Accuracy:  {report['entity_extraction_accuracy'] * 100:.1f}%")
    print(
        "MongoDB Retrieval Accuracy:  "
        + (f"{report['mongo_retrieval_accuracy'] * 100:.1f}%" if report["mongo_retrieval_accuracy"] is not None
           else "N/A (set expected_product_id on test cases to enable)")
    )
    print(
        "FAISS Retrieval Accuracy:    "
        + (f"{report['faiss_retrieval_accuracy'] * 100:.1f}%" if report["faiss_retrieval_accuracy"] is not None
           else "N/A (set expected_product_id on test cases to enable)")
    )
    print(f"End-to-End Success Rate:     {report['end_to_end_success_rate'] * 100:.1f}%")
    print(f"Avg Response Time:           {report['avg_response_time_sec']}s")
    if report["failures"]:
        print(f"\nFailures ({len(report['failures'])}):")
        for f in report["failures"]:
            print(f"  - \"{f['query']}\": {f['reason']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", help="Optional path to write the JSON report to")
    args = parser.parse_args()

    report = run_evaluation()
    _print_report(report)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nFull report written to {args.output}")
