import json
import logging
from enum import Enum
from backend.services.shopping_detector import is_shopping_query

logger = logging.getLogger(__name__)

class SessionState(Enum):
    CONTINUE_SESSION = "CONTINUE_SESSION"
    NEW_SHOPPING_SESSION = "NEW_SHOPPING_SESSION"
    EXIT_SHOPPING = "EXIT_SHOPPING"

async def detect_session_state(message: str, current_category: str, current_brand: str, gemini_wrapper) -> SessionState:
    """
    Determines the state of the session based on the new message and existing context.
    """
    # 1. Is it a shopping query at all?
    detection = is_shopping_query(message)
    if not detection["shopping"]:
        return SessionState.EXIT_SHOPPING
        
    # 2. Is there an active shopping context?
    if not current_category and not current_brand:
        # No active context to switch from
        return SessionState.NEW_SHOPPING_SESSION
        
    # 3. Use a fast LLM call to determine if it's a context switch
    # We ask the LLM if the new message is related to the current category/brand
    context_str = f"Category: {current_category or 'Any'}"
    if current_brand:
        context_str += f", Brand: {current_brand}"
        
    prompt = f"""You are a shopping assistant router. 
The user was previously shopping for: {context_str}.
Their new message is: "{message}"

Is the new message continuing the same shopping journey (e.g. asking for a budget, color, specs, comparing similar brands, or answering a follow-up question) OR are they asking for a completely different product category (e.g. switching from laptops to shoes)?

Reply ONLY with "CONTINUE" if they are continuing or refining the current journey.
Reply ONLY with "NEW" if they are switching to a completely new product category.
"""
    try:
        response = await gemini_wrapper.generate(prompt)
        response = response.strip().upper()
        
        if "NEW" in response:
            logger.info(f"Context Switch Detected: {context_str} -> {message}")
            return SessionState.NEW_SHOPPING_SESSION
        else:
            return SessionState.CONTINUE_SESSION
            
    except Exception as e:
        logger.error(f"Error in context switch LLM call: {e}")
        # Default to continue if LLM fails, as they are still shopping
        return SessionState.CONTINUE_SESSION
