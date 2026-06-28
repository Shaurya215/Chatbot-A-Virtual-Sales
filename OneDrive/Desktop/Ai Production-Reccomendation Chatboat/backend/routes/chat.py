"""
Updated Chat Route — Backward Compatible
==========================================
Same /chat POST endpoint, same JSON shape your React frontend expects.
New optional fields (situation, intent, implied_needs) available if
the frontend wants to use them.

MODIFIED FILE — Replace backend/routes/chat.py

⚠️  UPDATE THE IMPORTS BELOW to match your actual project structure.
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
    # New optional fields — frontend can use these or ignore them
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
    Main chat endpoint. Same API contract as before.

    POST /chat
    Body: {"message": "I'm going to Goa", "session_id": "optional"}
    Response: {"response": "...", "products": [...], "session_id": "..."}
    """
    message = request.message.strip()
    session_id = request.session_id or str(uuid.uuid4())

    if not message:
        return ChatResponse(
            response="Please type a message to get started!",
            session_id=session_id,
        )

    try:
        # ─────────────────────────────────────────────
        # ⚠️  UPDATE THESE IMPORTS for your project
        # ─────────────────────────────────────────────

        # Your Gemini client
        from backend.llm.client import chat_completion

        # The new pipeline
        from backend.llm.pipeline import run_pipeline

        # Your existing modules (pipeline wraps these)
        db_module = None
        faiss_module = None
        merger_module = None

        try:
            import backend.database as db_module
        except ImportError:
            logger.warning("database module not found")

        try:
            import backend.faiss_search as faiss_module
        except ImportError:
            logger.warning("faiss_search module not found")

        try:
            import backend.ranking_engine as merger_module
        except ImportError:
            logger.warning("merger module not found")

        # Create an async wrapper for the new pipeline to use
        import asyncio
        class GeminiClientWrapper:
            async def generate(self, prompt: str) -> str:
                return await asyncio.get_event_loop().run_in_executor(
                    None, 
                    chat_completion, 
                    "You are an AI assistant.", prompt, []
                )
        
        gemini_wrapper = GeminiClientWrapper()

        result = await run_pipeline(
            message=message,
            session_id=session_id
        )

        return ChatResponse(
            response=result.response,
            products=result.products,
            intent=result.intent
        )

    except Exception as e:
        logger.critical(f"Chat endpoint error: {e}", exc_info=True)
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
    from llm.memory import clear_session
    sid = request.session_id or ""
    if sid:
        clear_session(sid)
    return {"status": "cleared", "session_id": sid}


@router.get("/chat/health")
async def health():
    """Health check."""
    return {"status": "ok", "pipeline": "context-aware-v2"}
