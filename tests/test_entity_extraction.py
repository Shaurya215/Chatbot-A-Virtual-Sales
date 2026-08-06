"""
tests/test_entity_extraction.py
=================================
Unit tests for entity_extractor.py + slot_filler.py.
Run: python tests/test_entity_extraction.py
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.services.entity_extractor import extract_entities_deterministic, EntityExtractionResult
from backend.services.slot_filler import check_slots

PASS = "[PASS]"
FAIL = "[FAIL]"

def check(label: str, condition: bool):
    status = PASS if condition else FAIL
    print(f"  {status} {label}")
    return condition


def run_test(name: str, message: str, assertions: list[tuple]):
    """Run assertions against deterministic extraction of a message."""
    print(f"\n[TEST] {name}")
    print(f"  Input: '{message}'")
    result = extract_entities_deterministic(message)
    all_passed = True
    for field, expected in assertions:
        val = getattr(result, field, None)
        if isinstance(expected, str):
            passed = str(val).lower() == expected.lower() if val else False
        elif expected is None:
            passed = val is None
        elif callable(expected):
            passed = expected(val)
        else:
            passed = val == expected
        if not check(f"{field} = {val!r}  (expected: {expected!r})", passed):
            all_passed = False
    return all_passed


def test_slot_filler(name: str, message: str, entities: EntityExtractionResult, filled_slots: dict, expect_complete: bool, max_questions: int = 2):
    print(f"\n[SLOT] {name}")
    print(f"  Input: '{message}'")
    result = check_slots(entities, message, filled_slots, "test-session-1234")
    q_count = len(result.questions)
    c1 = check(f"is_complete={result.is_complete} (expected {expect_complete})", result.is_complete == expect_complete)
    c2 = check(f"question count={q_count} (max {max_questions})", q_count <= max_questions)
    if result.questions:
        for q in result.questions:
            print(f"    Question: {q.encode('ascii', 'replace').decode()}")
    return c1 and c2


# ──────────────────────────────────────────────────────────────────────────────
# ENTITY EXTRACTION TESTS
# ──────────────────────────────────────────────────────────────────────────────

all_results = []

# 1. Gaming laptop under 80k
all_results.append(run_test(
    "Gaming laptop under 80k",
    "Gaming laptop under 80k",
    [
        ("category",  "Laptop"),
        ("purpose",   "gaming"),
        ("max_price", 80000.0),
    ]
))

# 2. iPhone for camera under 60k
all_results.append(run_test(
    "iPhone for camera under 60k",
    "iPhone for camera under 60k",
    [
        ("category",  "Mobile"),
        ("brand",     "Apple"),
        ("max_price", 60000.0),
        ("purpose",   lambda v: "camera" in str(v).lower() if v else False),
    ]
))

# 3. Running shoes for men under 5000
all_results.append(run_test(
    "Running shoes for men under 5000",
    "Running shoes for men under 5000",
    [
        ("category",  "Fashion"),
        ("purpose",   "running"),
        ("gender",    "Men"),
        ("max_price", 5000.0),
    ]
))

# 4. Samsung phone
all_results.append(run_test(
    "Samsung phone",
    "Samsung phone",
    [
        ("category", "Mobile"),
        ("brand",    "Samsung"),
    ]
))

# 5. Budget only — under 30k
all_results.append(run_test(
    "Budget only — under 30k",
    "under 30k",
    [
        ("max_price", 30000.0),
        ("category",  None),
    ]
))

# 6. Brand only — Sony
all_results.append(run_test(
    "Brand only — Sony",
    "Sony",
    [
        ("brand",    "Sony"),
        ("category", None),
    ]
))

# 7. Purpose only — for coding
all_results.append(run_test(
    "Purpose only — for coding",
    "for coding",
    [
        ("purpose",  "programming"),
        ("category", None),
    ]
))

# 8. Coding laptop
all_results.append(run_test(
    "Coding laptop",
    "I need a coding laptop",
    [
        ("category", "Laptop"),
        ("purpose",  "programming"),
    ]
))

# 9. Video editing laptop
all_results.append(run_test(
    "Video editing laptop",
    "laptop for video editing",
    [
        ("category", "Laptop"),
        ("purpose",  lambda v: "video" in str(v).lower() if v else False),
    ]
))

# 10. TV for movies
all_results.append(run_test(
    "TV for movies",
    "Need a TV for watching movies",
    [
        ("category",    "Home & Kitchen"),
        ("subcategory", "TV"),
    ]
))

# 11. TV for cricket
all_results.append(run_test(
    "TV for cricket (sports)",
    "Need a TV for watching cricket",
    [
        ("category",    "Home & Kitchen"),
        ("subcategory", "TV"),
        ("purpose",     "sports"),
    ]
))

# 12. Family washing machine
all_results.append(run_test(
    "Family washing machine",
    "Need a washing machine for a family of four",
    [
        ("category",    "Home & Kitchen"),
        ("subcategory", "Washing Machine"),
        ("age_group",   "Family"),
    ]
))

# 13. Bluetooth headphones
all_results.append(run_test(
    "Bluetooth headphones",
    "Suggest good Bluetooth headphones",
    [
        ("category",      "Audio & Wearables"),
        ("subcategory",   "Headphones"),
        ("connectivity",  lambda v: "BLUETOOTH" in (v or [])),
    ]
))

# 14. Women's running shoes
all_results.append(run_test(
    "Women's running shoes",
    "Running shoes for women",
    [
        ("category", "Fashion"),
        ("purpose",  "running"),
        ("gender",   "Women"),
    ]
))

# 15. Laptop with RTX 4060
all_results.append(run_test(
    "Laptop with RTX 4060",
    "I need a laptop with RTX 4060",
    [
        ("category", "Laptop"),
        ("gpu",      lambda v: "RTX" in str(v).upper() if v else False),
    ]
))

# 16. Laptop with 32GB RAM
all_results.append(run_test(
    "Laptop with 32GB RAM",
    "Laptop with 32GB RAM",
    [
        ("category", "Laptop"),
        ("ram",      "32GB"),
    ]
))

# 17. Budget range 50k–70k
all_results.append(run_test(
    "Budget range 50k-70k",
    "Phone between 50k to 70k",
    [
        ("category",  "Mobile"),
        ("min_price", 50000.0),
        ("max_price", 70000.0),
    ]
))

# 18. Lakh budget
all_results.append(run_test(
    "Budget 1.5 lakh laptop",
    "laptop under 1.5 lakh",
    [
        ("category",  "Laptop"),
        ("max_price", 150000.0),
    ]
))

# 19. OnePlus phone
all_results.append(run_test(
    "OnePlus phone",
    "OnePlus phone",
    [
        ("category", "Mobile"),
        ("brand",    "OnePlus"),
    ]
))

# 20. Nike running shoes
all_results.append(run_test(
    "Nike running shoes",
    "Nike running shoes",
    [
        ("brand",   "Nike"),
        ("category", "Fashion"),
        ("purpose",  "running"),
    ]
))


# ──────────────────────────────────────────────────────────────────────────────
# MERGING TESTS
# ──────────────────────────────────────────────────────────────────────────────

print("\n\n== ENTITY MERGING TESTS ==")

print("\n[MERGE] Session has Laptop+80k, new message adds Lenovo brand")
session_e = EntityExtractionResult(category="Laptop", max_price=80000.0, confidence=0.5)
new_e = extract_entities_deterministic("Lenovo")
merged = new_e.merge_with_session(session_e)
check("merged.category = Laptop", merged.category == "Laptop")
check("merged.brand = Lenovo",    merged.brand == "Lenovo")
check("merged.max_price = 80000", merged.max_price == 80000.0)

print("\n[MERGE] New message has brand+budget, session has category — all should combine")
session_e2 = EntityExtractionResult(category="Mobile", confidence=0.5)
new_e2 = extract_entities_deterministic("Samsung under 30k")
merged2 = new_e2.merge_with_session(session_e2)
check("merged.category = Mobile",  merged2.category == "Mobile")
check("merged.brand = Samsung",    merged2.brand == "Samsung")
check("merged.max_price = 30000",  merged2.max_price == 30000.0)


# ──────────────────────────────────────────────────────────────────────────────
# SLOT FILLING TESTS
# ──────────────────────────────────────────────────────────────────────────────

print("\n\n== SLOT FILLING TESTS ==")

# 1. "Need a laptop" → should ask budget + purpose
e1 = extract_entities_deterministic("Need a laptop")
all_results.append(test_slot_filler(
    "Need a laptop — should ask 2 questions",
    "Need a laptop", e1, {},
    expect_complete=False, max_questions=2
))

# 2. "Gaming laptop under 80k" → sufficient, skip questions
e2 = extract_entities_deterministic("Gaming laptop under 80k")
all_results.append(test_slot_filler(
    "Gaming laptop under 80k — proceed to retrieval",
    "Gaming laptop under 80k", e2, {},
    expect_complete=True
))

# 3. "iPhone under 60k for camera" → sufficient
e3 = extract_entities_deterministic("iPhone under 60k for camera")
all_results.append(test_slot_filler(
    "iPhone under 60k for camera — proceed to retrieval",
    "iPhone under 60k for camera", e3, {},
    expect_complete=True
))

# 4. "Need a phone" → ask budget + purpose
e4 = extract_entities_deterministic("Need a phone")
all_results.append(test_slot_filler(
    "Need a phone — ask slots",
    "Need a phone", e4, {},
    expect_complete=False, max_questions=2
))

# 5. Budget already filled in session — only ask purpose
e5 = extract_entities_deterministic("Need a laptop")
all_results.append(test_slot_filler(
    "Laptop — budget already filled — only ask purpose",
    "Need a laptop", e5, {"budget": True},
    expect_complete=False, max_questions=1
))

# 6. Running shoes — no required slots → proceed directly
e6 = extract_entities_deterministic("Running shoes for men")
all_results.append(test_slot_filler(
    "Running shoes — no mandatory slots",
    "Running shoes for men", e6, {},
    expect_complete=True
))

# 7. Samsung Galaxy S24 — named product, bypass
e7 = extract_entities_deterministic("Samsung Galaxy S24")
all_results.append(test_slot_filler(
    "Named product (Samsung Galaxy S24) — bypass slots",
    "Samsung Galaxy S24", e7, {},
    expect_complete=True
))


# ──────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────────────────────────────────────

total = len(all_results)
passed = sum(all_results)
failed = total - passed

print(f"\n{'='*60}")
print(f"TOTAL: {total} | PASSED: {passed} | FAILED: {failed}")
print(f"{'='*60}")
sys.exit(0 if failed == 0 else 1)
