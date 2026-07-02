"""
backend/routes/chat.py
=======================
Backward-compatible chat endpoint.
Same /chat POST shape your React frontend already expects.

CHANGES FROM ORIGINAL:
  FIX 1: Removed broken `import backend.ranking_engine` (module is merger.py)
  FIX 2: Removed dead GeminiClientWrapper (was created but never used)
  FIX 3: Fixed /chat/clear import path: llm.memory → backend.llm.memory
  FIX 4: Added session_id to ChatResponse so frontend receives it back
"""

import uuid
import logging
from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import Optional

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Request/Response models (same shape as your current frontend) ──

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    products: list = Field(default_factory=list)
    session_id: str = ""
    # Optional fields — frontend can use or ignore
    intent: str = ""
    situation: str = ""
    implied_needs: list = Field(default_factory=list)
    gemini_calls: int = 0
    fallback_used: bool = False
    fallback_tier: int = 0
    processing_time_ms: int = 0


# ── Chat endpoint ──

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint.

    POST /chat
    Body:     {"message": "I'm going to Goa", "session_id": "optional-uuid"}
    Response: {"response": "...", "products": [...], "session_id": "..."}
    """
    message    = request.message.strip()
    session_id = request.session_id or str(uuid.uuid4())

    if not message:
        return ChatResponse(
            response="Please type a message to get started!",
            session_id=session_id,
        )

    try:
        # FIX 1 + FIX 2: Clean single import — no dead wrapper, no wrong module name
        from backend.llm.pipeline import run_pipeline

        result = await run_pipeline(
            message=message,
            session_id=session_id,
        )

        return ChatResponse(
            response=result.response,
            products=result.products,
            session_id=session_id,
            intent=result.intent,
            fallback_used=result.fallback,
        )

    except Exception as e:
        logger.critical("Chat endpoint error: %s", e, exc_info=True)
        return ChatResponse(
            response="Something went wrong, but I'm still here! Try asking again.",
            session_id=session_id,
            fallback_used=True,
            fallback_tier=3,
        )


# ── Session management ──

@router.post("/chat/clear")
async def clear_chat_session(request: ChatRequest):
    """Clear session memory."""
    # FIX 3: Correct import path (was: from llm.memory import clear_session)
    from backend.llm.memory import memory
    sid = request.session_id or ""
    if sid:
        memory.clear_session(sid)
    return {"status": "cleared", "session_id": sid}


@router.get("/chat/health")
async def health():
    """Health check."""
    return {"status": "ok", "pipeline": "context-aware-v2"}