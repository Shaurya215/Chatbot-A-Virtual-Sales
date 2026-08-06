"""
backend/llm/goal.py

Goal Detector Engine:
Whenever the user changes the shopping objective, automatically create a new goal.
Goal-specific entities must be cleared while generic preferences remain.
"""

import logging
from dataclasses import dataclass
from backend.llm.client import chat_completion
import json
import re

logger = logging.getLogger(__name__)

GOAL_SYSTEM_PROMPT = """
You are a Goal Detector for an AI Product Recommendation Assistant.
Your job is to determine if the user is changing their primary shopping goal.

Analyze the user's current message against their active goal.
Output a JSON object with:
- "is_new_goal": boolean (true if the user is looking for a completely different type of product/category)
- "goal_type": string (the new goal category or objective, e.g., "laptop", "phone", "travel bundle")
- "reasoning": string (brief explanation)

Example:
Active Goal: "Looking for a gaming laptop"
Message: "Actually I want to buy a camera instead"
-> {"is_new_goal": true, "goal_type": "camera", "reasoning": "User explicitly switched from laptop to camera"}

Example 2:
Active Goal: "Looking for an iPhone"
Message: "My budget is 50k"
-> {"is_new_goal": false, "goal_type": "phone", "reasoning": "User is refining the existing goal with budget constraint"}
"""

@dataclass
class GoalDetectionResult:
    is_new_goal: bool
    goal_type: str
    reasoning: str

def detect_goal_change(message: str, current_goal: str) -> GoalDetectionResult:
    if not current_goal:
        return GoalDetectionResult(is_new_goal=True, goal_type="general", reasoning="No active goal")

    # Short messages (<= 6 words) or budget replies are usually slot answers (e.g. "my budget is 1 lakh").
    # They should NOT trigger a goal change to prevent context wiping.
    msg_lower = message.lower()
    budget_keywords = ["budget", "under", "above", "lakh", "lac", "k", "thousand", "rupee"]
    if len(message.split()) <= 6 or any(kw in msg_lower for kw in budget_keywords):
        return GoalDetectionResult(is_new_goal=False, goal_type=current_goal, reasoning="Short/Slot message bypass")

    user_prompt = f"Active Goal: '{current_goal}'\nCurrent Message: '{message}'\n\nIs this a new goal? Output JSON."
    
    raw = chat_completion(
        system=GOAL_SYSTEM_PROMPT,
        user_message=user_prompt,
        history=[],
        max_tokens=150,
        temperature=0.0
    )

    if not raw:
        return GoalDetectionResult(is_new_goal=False, goal_type=current_goal, reasoning="LLM failure, fallback to current goal")

    try:
        clean = re.sub(r"```[a-z]*", "", raw).replace("```", "").strip()
        data = json.loads(clean)
        return GoalDetectionResult(
            is_new_goal=data.get("is_new_goal", False),
            goal_type=data.get("goal_type", current_goal),
            reasoning=data.get("reasoning", "")
        )
    except Exception as e:
        logger.error(f"Failed to parse Goal Detection: {e}")
        return GoalDetectionResult(is_new_goal=False, goal_type=current_goal, reasoning="Parse error")
