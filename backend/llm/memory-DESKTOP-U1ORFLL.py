"""
backend/llm/memory.py  [UPGRADED v4]
───────────────────────────────────
UPGRADE: SessionContext now correctly stores all new ExtractedQuery fields.
"""

import logging
import time
import uuid
import json
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional

from app.services.redis_service import redis_client

logger = logging.getLogger(__name__)

SESSION_TTL_MINUTES = 30
MAX_HISTORY_TURNS   = 20
MAX_SESSIONS        = 500

# ── Conversation State (structured memory) ───────────────────────────────────────

@dataclass
class ConversationState:
    """
    Structured memory extracted from conversation.
    Updated progressively as user provides more information.
    """
    current_task:       Optional[str]   = None
    shopping_stage:     Optional[str]   = None
    category:           Optional[str]   = None
    product_type:       Optional[str]   = None
    brand:              Optional[str]   = None
    color:              Optional[str]   = None
    budget:             Optional[float] = None
    situation:          Optional[str]   = None
    waiting_for:        Optional[str]   = None
    last_products:      list[str]       = field(default_factory=list)
    preference_signals: list[str]       = field(default_factory=list)
    not_found_count:    int             = 0
    shown_product_ids:  list[str]       = field(default_factory=list)
    rejected_ids:       list            = field(default_factory=list)
    interested_ids:     list[str]       = field(default_factory=list)
    asked_questions:    list[str]       = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "current_task":   self.current_task,
            "shopping_stage": self.shopping_stage,
            "category":       self.category,
            "product_type":   self.product_type,
            "brand":          self.brand,
            "color":          self.color,
            "budget":         self.budget,
            "situation":      self.situation,
            "waiting_for":    self.waiting_for,
            "last_products":  self.last_products,
            "preference_signals": self.preference_signals,
            "not_found_count": self.not_found_count,
            "shown_product_ids": self.shown_product_ids,
            "rejected_ids": self.rejected_ids,
            "interested_ids": self.interested_ids,
            "asked_questions": self.asked_questions,
        }
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            current_task=data.get("current_task"),
            shopping_stage=data.get("shopping_stage"),
            category=data.get("category"),
            product_type=data.get("product_type"),
            brand=data.get("brand"),
            color=data.get("color"),
            budget=data.get("budget"),
            situation=data.get("situation"),
            waiting_for=data.get("waiting_for"),
            last_products=data.get("last_products", []),
            preference_signals=data.get("preference_signals", []),
            not_found_count=data.get("not_found_count", 0),
            shown_product_ids=data.get("shown_product_ids", []),
            rejected_ids=data.get("rejected_ids", []),
            interested_ids=data.get("interested_ids", []),
            asked_questions=data.get("asked_questions", []),
        )

# ── Session ────────────────────────────────────────────────────────────────────

@dataclass
class Session:
    session_id:  str
    history:     list[dict]    = field(default_factory=list)
    context:     ConversationState = field(default_factory=ConversationState)
    created_at:  float         = field(default_factory=time.time)
    last_active: float         = field(default_factory=time.time)

    def is_expired(self) -> bool:
        return (time.time() - self.last_active) / 60 > SESSION_TTL_MINUTES

    def touch(self) -> None:
        self.last_active = time.time()

    def add_turn(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > MAX_HISTORY_TURNS * 2:
            self.history = self.history[-(MAX_HISTORY_TURNS * 2):]
        self.touch()


# ── Manager ────────────────────────────────────────────────────────────────────

class ConversationMemory:

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = Lock()
        
    def _load_from_db(self, session_id: str) -> Optional[Session]:
        try:
            data_str = redis_client.get(f"session:{session_id}")
            if data_str:
                data = json.loads(data_str)
                s = Session(session_id=session_id)
                s.history = data.get("history", [])
                s.context = ConversationState.from_dict(data.get("context", {}))
                s.created_at = data.get("created_at", time.time())
                s.last_active = data.get("last_active", time.time())
                return s
        except Exception as e:
            logger.error("Failed to load session from Redis: %s", e)
        return None

    def _save_to_db(self, session: Session) -> None:
        try:
            data = {
                "history": session.history,
                "context": session.context.to_dict(),
                "created_at": session.created_at,
                "last_active": session.last_active
            }
            # Save to redis with TTL
            redis_client.setex(f"session:{session.session_id}", SESSION_TTL_MINUTES * 60, json.dumps(data))
        except Exception as e:
            logger.error("Failed to save session to Redis: %s", e)

    def _get_session(self, session_id: str) -> Optional[Session]:
        s = self._sessions.get(session_id)
        if s is None:
            s = self._load_from_db(session_id)
            if s:
                self._sessions[session_id] = s
        if s and s.is_expired():
            if session_id in self._sessions:
                del self._sessions[session_id]
            return None
        return s

    # ── Existing API (unchanged — backward compatible) ─────────────────────────

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        with self._lock:
            self._evict_expired()
            if len(self._sessions) >= MAX_SESSIONS:
                self._evict_oldest()
            s = Session(session_id=session_id)
            self._sessions[session_id] = s
            self._save_to_db(s)
        logger.info("Session created: %s", session_id)
        return session_id

    def session_exists(self, session_id: str) -> bool:
        with self._lock:
            s = self._get_session(session_id)
            return s is not None

    def get_history(self, session_id: str) -> list[dict]:
        with self._lock:
            s = self._get_session(session_id)
            if s is None: return []
            s.touch()
            self._save_to_db(s)
            return list(s.history)

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError(f"Invalid role '{role}'.")
        with self._lock:
            s = self._get_session(session_id)
            if not s:
                s = Session(session_id=session_id)
                self._sessions[session_id] = s
            s.add_turn(role, content)
            self._save_to_db(s)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
            try:
                redis_client.delete(f"session:{session_id}")
            except Exception as e:
                logger.error("Failed to delete session from Redis: %s", e)
            logger.info("Session cleared: %s", session_id)

    def get_stats(self) -> dict:
        with self._lock:
            active = sum(1 for s in self._sessions.values() if not s.is_expired())
            return {
                "total_sessions":  len(self._sessions),
                "active_sessions": active,
                "max_sessions":    MAX_SESSIONS,
                "ttl_minutes":     SESSION_TTL_MINUTES,
            }

    # ── NEW API (structured context) ───────────────────────────────────────────

    def get_context(self, session_id: str) -> ConversationState:
        with self._lock:
            s = self._get_session(session_id)
            if s is None:
                return ConversationState()
            return s.context

    def update_context(self, session_id: str, **kwargs) -> None:
        with self._lock:
            s = self._get_session(session_id)
            if not s:
                s = Session(session_id=session_id)
                self._sessions[session_id] = s
            
            ctx = s.context
            for key, value in kwargs.items():
                if hasattr(ctx, key):
                    setattr(ctx, key, value)
            self._save_to_db(s)

    def clear_category_slots(self, session_id: str) -> None:
        """Reset ALL shopping-specific slots when the user switches category or goal."""
        with self._lock:
            s = self._get_session(session_id)
            if not s:
                return
            ctx = s.context
            # Clear all state slots
            ctx.category = None
            ctx.brand = None
            ctx.budget = None
            ctx.product_type = None
            ctx.color = None
            ctx.situation = None
            ctx.waiting_for = None
            self._save_to_db(s)

    def add_shown_products(self, session_id: str, product_ids: list[str]) -> None:
        with self._lock:
            s = self._get_session(session_id)
            if not s:
                return
            ctx = s.context
            for pid in product_ids:
                if pid not in ctx.shown_product_ids:
                    ctx.shown_product_ids.append(pid)
            ctx.shown_product_ids = ctx.shown_product_ids[-50:]
            self._save_to_db(s)

    def add_preference_signal(self, session_id: str, signal: str) -> None:
        with self._lock:
            s = self._get_session(session_id)
            if not s:
                return
            ctx = s.context
            if signal not in ctx.preference_signals:
                ctx.preference_signals.append(signal)
                ctx.preference_signals = ctx.preference_signals[-10:]
            self._save_to_db(s)

    def get_shown_ids(self, session_id: str) -> set[str]:
        with self._lock:
            s = self._get_session(session_id)
            if s is None:
                return set()
            return set(s.context.shown_product_ids)

    def _evict_expired(self) -> None:
        expired = [sid for sid, s in self._sessions.items() if s.is_expired()]
        for sid in expired:
            del self._sessions[sid]

    def _evict_oldest(self) -> None:
        if not self._sessions:
            return
        oldest = min(self._sessions, key=lambda sid: self._sessions[sid].last_active)
        del self._sessions[oldest]

memory = ConversationMemory()
