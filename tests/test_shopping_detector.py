import sys
import os

# Add backend to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.services.shopping_detector import is_shopping_query

TEST_CASES = [
    # --- Shopping Queries ---
    ("I want to buy a laptop", True, "Pipeline"),
    ("show me some good phones under 30000", True, "Pipeline"),
    ("what is the price of iphone 15?", True, "Pipeline"),
    ("suggest a good camera for photography", True, "Pipeline"),
    ("looking for cheap sneakers", True, "Pipeline"),
    ("recommend a smart tv for my living room", True, "Pipeline"),
    ("where to find the best deals on macbook?", True, "Pipeline"),
    ("i need a new pair of shoes", True, "Pipeline"),
    ("buy noise cancelling headphones", True, "Pipeline"),
    ("any discount on samsung s24?", True, "Pipeline"),
    
    # --- Brand-only Queries ---
    ("samsung", True, "Pipeline"),
    ("apple", True, "Pipeline"),
    ("sony", True, "Pipeline"),
    ("nike", True, "Pipeline"),
    ("oneplus", True, "Pipeline"),
    
    # --- Budget-only Queries ---
    ("under 50k", True, "Pipeline"),
    ("less than 20000", True, "Pipeline"),
    ("my budget is 15000", True, "Pipeline"),
    ("cheap", True, "Pipeline"),
    ("expensive ones", True, "Pipeline"),

    # --- Comparison Queries ---
    ("compare samsung and apple", True, "Pipeline"),
    ("which is better iphone 14 or 15?", True, "Pipeline"),
    ("macbook air m1 vs m2", True, "Pipeline"),
    ("is led better than oled?", True, "Pipeline"),
    
    # --- Follow-up Questions (Shopping Context) ---
    ("yes", True, "Pipeline"), # Ambiguous but should default to shopping if in context, detector might struggle without history
    ("no, something cheaper", True, "Pipeline"),
    ("show me more like the first one", True, "Pipeline"),
    ("what about the battery life?", True, "Pipeline"),
    
    # --- Hinglish / Slang Shopping Queries ---
    ("bhai ek badhiya phone dikha 20k me", True, "Pipeline"),
    ("saste me koi laptop batao", True, "Pipeline"),
    ("mujhe shoes lene hai", True, "Pipeline"),
    ("iphone ka kya price chal raha hai?", True, "Pipeline"),
    ("koi achi smartwatch recommend karo", True, "Pipeline"),
    
    # --- Non-shopping Queries ---
    ("I want to go to Goa", False, "General Chat"),
    ("what is the weather like today?", False, "General Chat"),
    ("write a python script to sort an array", False, "General Chat"),
    ("how do you solve quadratic equations?", False, "General Chat"),
    ("tell me a funny joke", False, "General Chat"),
    ("what is the capital of France?", False, "General Chat"),
    ("who won the world cup in 2011?", False, "General Chat"),
    ("suggest a good movie to watch", False, "General Chat"), # Movie recommendation is non-shopping in this context
    ("book a flight to london", False, "General Chat"),
    ("how to cook butter chicken", False, "General Chat"),
    
    # --- Greetings / General Chat ---
    ("hello", False, "General Chat"),
    ("hi there", False, "General Chat"),
    ("how are you doing today?", False, "General Chat"),
    ("good morning", False, "General Chat"),
    ("who created you?", False, "General Chat"),

    # --- Mixed / Edge Cases ---
    ("I am traveling to Goa next week, suggest a good camera", True, "Pipeline"), # Mixed: Travel + Camera shopping
    ("My phone broke, what should I do?", False, "General Chat"), # Ambiguous, leans towards troubleshooting
    ("Can I play games on python?", False, "General Chat"), # Contains "games" but is coding related
    ("Are you an AI?", False, "General Chat"),
    ("test", False, "General Chat")
]

def run_tests():
    print(f"{'Query':<50} | {'Expected':<15} | {'Actual (Shop?)':<15} | {'Confidence':<10} | {'Routing':<15} | {'Status':<10}")
    print("-" * 125)
    
    passed = 0
    failed = 0

    for query, expected_shopping, expected_routing in TEST_CASES:
        result = is_shopping_query(query)
        actual_shopping = result["shopping"]
        confidence = result["confidence"]
        actual_routing = "Pipeline" if actual_shopping else "General Chat"
        status = "[PASS]" if actual_shopping == expected_shopping else "[FAIL]"
        if actual_shopping == expected_shopping:
            passed += 1
        else:
            failed += 1
            
        print(f"{query[:48]:<50} | {str(expected_shopping):<15} | {str(actual_shopping):<15} | {confidence:<10} | {actual_routing:<15} | {status:<10}")

    print("-" * 125)
    print(f"Total Tests: {len(TEST_CASES)} | Passed: {passed} | Failed: {failed}")
    
    return failed == 0

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
