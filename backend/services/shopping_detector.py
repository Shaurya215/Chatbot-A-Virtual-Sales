import re
from typing import Dict, Union, Optional

class ShoppingDetector:
    """
    A lightweight, rule-based detector to classify if a user's query is related to shopping.
    Returns whether the query is shopping-related and a confidence score.
    """

    def __init__(self):
        # Shopping triggers
        self.shopping_keywords = {
            "buy", "purchase", "shop", "price", "cost", "cheap", "expensive",
            "recommend", "recommendation", "suggest", "suggestion",
            "looking for", "want to get", "where to find", "laptop", "phone",
            "iphone", "macbook", "samsung", "camera", "tv", "sneakers", "shoes",
            "discount", "offer", "sale", "budget", "under", "compare", "vs", "better",
            "apple", "sony", "nike", "oneplus", "less", "shoes", "smartwatch", "batao", "dikha",
            "lene", "achi"
        }
        
        # Non-shopping / General conversation triggers
        self.general_keywords = {
            "hello", "hi", "hey", "how are you", "what's up", "joke", "funny",
            "weather", "rain", "temperature", "forecast",
            "code", "programming", "python", "javascript", "react", "fastapi", "html",
            "math", "calculate", "solve", "equation",
            "travel", "goa", "flight", "hotel", "visit", "trip", "vacation"
        }

        # Regex patterns for stronger intent detection
        self.intent_patterns = [
            r"i want (to buy|an? )",
            r"show me (some )?(good )?",
            r"(what is|what's|ka kya) the price of",
            r"compare \w+ (and|with) \w+",
            r"best \w+ under \d+",
            r"under \d+[kK]?",
            r"less than \d+",
            r"my budget is \d+",
            r"vs",
            r"better"
        ]

    def _calculate_score(self, text: str) -> float:
        text_lower = text.lower()
        words = set(re.findall(r'\b\w+\b', text_lower))
        
        shopping_matches = len(self.shopping_keywords.intersection(words))
        general_matches = len(self.general_keywords.intersection(words))
        
        # Check regex patterns
        pattern_matches = sum(1 for pattern in self.intent_patterns if re.search(pattern, text_lower))
        
        # Base confidence calculation
        score = 0.0
        
        if pattern_matches > 0:
            score += 0.4 + (0.1 * pattern_matches)
            
        if shopping_matches > 0:
            score += 0.3 + (0.05 * shopping_matches)
            
        if general_matches > 0:
            score -= 0.3 + (0.05 * general_matches)
            
        # Clamp between 0.0 and 1.0
        return max(0.0, min(1.0, score))

    def detect(self, query: str, fallback_llm_func=None) -> Dict[str, Union[bool, float]]:
        """
        Detect if the query is shopping related.
        
        :param query: User's input message
        :param fallback_llm_func: Optional callable that takes (query) and returns dict with 'shopping' and 'confidence'
        """
        confidence = self._calculate_score(query)
        
        # Thresholds
        HIGH_CONFIDENCE_SHOPPING = 0.5
        HIGH_CONFIDENCE_GENERAL = 0.2
        
        if confidence >= HIGH_CONFIDENCE_SHOPPING:
            return {"shopping": True, "confidence": round(confidence, 2)}
        elif confidence <= HIGH_CONFIDENCE_GENERAL:
            return {"shopping": False, "confidence": round(confidence, 2)}
        
        # Ambiguous case: rely on LLM fallback if provided
        if fallback_llm_func:
            try:
                # Expecting the LLM function to return a dict like {"shopping": True, "confidence": 0.8}
                return fallback_llm_func(query)
            except Exception:
                # If LLM fails, default to conservative rule-based result
                pass
                
        # If no LLM or LLM fails, use a strict threshold
        is_shopping = confidence >= 0.3
        return {"shopping": is_shopping, "confidence": round(confidence, 2)}

# Singleton instance
detector = ShoppingDetector()

def is_shopping_query(query: str, fallback_llm=None) -> Dict[str, Union[bool, float]]:
    """Convenience method."""
    return detector.detect(query, fallback_llm)
