import json
import logging
import os
import sys
import time
import uuid
from typing import Any, Dict, List, Optional
from datetime import datetime

import redis
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Fix Windows console encoding for emojis if needed
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

load_dotenv()
logger = logging.getLogger(__name__)

# ── Schema ──────────────────────────────────────────────────────────────────

class SessionSchema(BaseModel):
    """
    Unified Session Schema combining requested fields with required pipeline fields.
    """
    # Requested fields
    session_id: str
    shopping_topic: Optional[str] = None
    intent: Optional[str] = None
    category: Optional[str] = None
    budget: Optional[float] = None  # Mapping budget_ceiling to budget
    brand: Optional[str] = None
    purpose: Optional[str] = None
    product: Optional[str] = None
    followup_count: int = 0
    asked_questions: List[str] = Field(default_factory=list)
    history: List[Dict[str, str]] = Field(default_factory=list)
    last_updated: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    
    # Existing pipeline compatibility fields
    situation_key: Optional[str] = None
    situation_label: Optional[str] = None
    budget_ceiling: Optional[float] = None
    budget_floor: Optional[float] = None
    preferred_category: Optional[str] = None
    preferred_brand: Optional[str] = None
    color: Optional[str] = None
    storage: Optional[str] = None
    ram: Optional[str] = None
    rating: Optional[str] = None
    last_keywords: Optional[str] = None
    shown_product_ids: List[str] = Field(default_factory=list)
    rejected_ids: List[str] = Field(default_factory=list)
    interested_ids: List[str] = Field(default_factory=list)
    not_found_count: int = 0
    preference_signals: List[str] = Field(default_factory=list)
    filled_slots: Dict[str, Any] = Field(default_factory=dict)


# ── Configuration ───────────────────────────────────────────────────────────

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_USERNAME = os.getenv("REDIS_USERNAME", "default")
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")
REDIS_DB = os.getenv("REDIS_DB", "0")

TTL_SECONDS = 30 * 60  # 30 minutes
MAX_HISTORY = 15

# ── Session Manager ─────────────────────────────────────────────────────────

class SessionManager:
    def __init__(self):
        self.use_fallback = False
        self._fallback_memory: Dict[str, str] = {}
        
        try:
            self.client = redis.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                username=REDIS_USERNAME,
                password=REDIS_PASSWORD,
                db=REDIS_DB,
                decode_responses=True
            )
            self.client.ping()
            logger.info("✅ Redis Session Manager Connected Successfully!")
        except Exception as e:
            logger.warning(f"❌ Redis Connection Failed: {e}. Using in-memory fallback.")
            self.use_fallback = True

    def create_session(self, session_id: Optional[str] = None) -> SessionSchema:
        """Create and save a fresh session."""
        if not session_id:
            session_id = str(uuid.uuid4())
            
        session = SessionSchema(session_id=session_id)
        self.save_session(session_id, session)
        logger.info(f"Session Created: {session_id}")
        return session

    def get_session(self, session_id: str) -> SessionSchema:
        """Load session from Redis. If missing or expired, create a new one."""
        if self.use_fallback:
            data = self._fallback_memory.get(session_id)
        else:
            try:
                data = self.client.get(f"session:{session_id}")
            except Exception as e:
                logger.error(f"Redis get error for {session_id}: {e}")
                data = None

        if data:
            try:
                session_dict = json.loads(data)
                session = SessionSchema(**session_dict)
                logger.info(f"Session Loaded: {session_id}")
                
                # Refresh TTL on load
                self.save_session(session_id, session, log=False)
                return session
            except Exception as e:
                logger.error(f"Failed to parse session {session_id}: {e}")
                
        # If expired, unparseable, or new
        logger.info(f"Session not found or expired. Creating new session: {session_id}")
        return self.create_session(session_id)

    def save_session(self, session_id: str, session: SessionSchema, log: bool = True) -> None:
        """Persist session to Redis with TTL."""
        session.last_updated = datetime.utcnow().isoformat()
        
        # Mirror legacy fields to requested schema
        session.category = session.preferred_category or session.category
        session.budget = session.budget_ceiling or session.budget
        session.brand = session.preferred_brand or session.brand

        # Ensure history doesn't exceed 15 messages
        if len(session.history) > MAX_HISTORY:
            session.history = session.history[-MAX_HISTORY:]

        data = session.model_dump_json()
        
        if self.use_fallback:
            self._fallback_memory[session_id] = data
        else:
            try:
                self.client.setex(f"session:{session_id}", TTL_SECONDS, data)
                if log:
                    logger.info(f"Session Saved: {session_id}")
            except Exception as e:
                logger.error(f"Redis set error for {session_id}: {e}")

    def update_session(self, session_id: str, updates: Dict[str, Any]) -> SessionSchema:
        """Update specific fields in the session."""
        session = self.get_session(session_id)
        
        for key, value in updates.items():
            if hasattr(session, key):
                setattr(session, key, value)
                
        self.save_session(session_id, session)
        logger.info(f"Session Updated: {session_id} with keys {list(updates.keys())}")
        return session

    def clear_session(self, session_id: str) -> None:
        """Remove session from Redis."""
        if self.use_fallback:
            self._fallback_memory.pop(session_id, None)
        else:
            try:
                self.client.delete(f"session:{session_id}")
            except Exception as e:
                logger.error(f"Redis delete error for {session_id}: {e}")
                
        logger.info(f"Session Cleared: {session_id}")

    def append_history(self, session_id: str, role: str, message: str) -> None:
        """Append a message to the conversation history."""
        session = self.get_session(session_id)
        session.history.append({"role": role, "content": message})
        self.save_session(session_id, session)
        logger.info(f"History Updated: {session_id} (Role: {role})")

    def increment_followup_count(self, session_id: str) -> None:
        """Increment the followup question counter."""
        session = self.get_session(session_id)
        session.followup_count += 1
        self.save_session(session_id, session)
        logger.info(f"Follow-up Count for {session_id}: {session.followup_count}")

    def reset_if_new_shopping_topic(self, session_id: str, new_category: Optional[str]) -> SessionSchema:
        """
        Check if the category has changed.
        Do not reset for continuation queries (where new_category is None).
        If changed, flush category-specific data.
        """
        session = self.get_session(session_id)
        
        if not new_category:
            return session
            
        current_cat = session.preferred_category or session.category
        
        if current_cat and new_category.lower() != current_cat.lower():
            logger.info(f"Topic Changed: {session_id} from {current_cat} to {new_category}")
            # Reset category-specific slots
            session.shopping_topic = new_category
            session.category = new_category
            session.preferred_category = new_category
            session.budget = None
            session.budget_ceiling = None
            session.budget_floor = None
            session.brand = None
            session.preferred_brand = None
            session.purpose = None
            session.color = None
            session.storage = None
            session.ram = None
            session.followup_count = 0
            session.asked_questions = []
            session.filled_slots = {}
            # Keep history and preference signals, flush context
            self.save_session(session_id, session)
            
        return session

    def has_question_been_asked(self, session_id: str, question: str) -> bool:
        """Check if a follow-up question was already asked."""
        session = self.get_session(session_id)
        return question in session.asked_questions

    def mark_question_asked(self, session_id: str, question: str) -> None:
        """Mark a question as asked."""
        session = self.get_session(session_id)
        if question not in session.asked_questions:
            session.asked_questions.append(question)
            self.save_session(session_id, session)

# Global singleton
session_manager = SessionManager()
