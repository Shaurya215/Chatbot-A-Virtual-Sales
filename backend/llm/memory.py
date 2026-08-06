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

# ── Session context (structured memory) ───────────────────────────────────────

@dataclass
class SessionContext:
    """
    Structured memory extracted from conversation.
    Updated progressively as user provides more information.
    """
    # Shopping Active State
    shopping_active:    bool            = False
    current_stage:      str             = "START"

    # Core Entity State
    current_goal:       Optional[str]   = None
    current_product:    Optional[str]   = None
    preferred_category: Optional[str]   = None
    subcategory:        Optional[str]   = None
    preferred_brand:    Optional[str]   = None
    
    # Specs & Preferences
    budget_ceiling:     Optional[float] = None
    budget_floor:       Optional[float] = None
    purpose:            Optional[str]   = None
    color:              Optional[str]   = None
    size:               Optional[str]   = None
    gender:             Optional[str]   = None
    occasion:           Optional[str]   = None
    storage:            Optional[str]   = None
    ram:                Optional[str]   = None
    rating:             Optional[str]   = None
    
    # Situation Context
    situation_key:      Optional[str]   = None
    situation_label:    Optional[str]   = None

    # Follow-up & Slot Tracking
    pending_question:   Optional[str]   = None
    pending_slot:       Optional[str]   = None
    filled_slots:       dict            = field(default_factory=dict)
    asked_questions:    list[str]       = field(default_factory=list)

    # Product Tracking
    last_keywords:      Optional[str]   = None
    shown_product_ids:  list[str]       = field(default_factory=list)
    rejected_ids:       list            = field(default_factory=list) 
    interested_ids:     list[str]       = field(default_factory=list)
    not_found_count:    int             = 0
    preference_signals: list[str]       = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "shopping_active":    self.shopping_active,
            "current_stage":      self.current_stage,
            "current_goal":       self.current_goal,
            "current_product":    self.current_product,
            "preferred_category": self.preferred_category,
            "subcategory":        self.subcategory,
            "preferred_brand":    self.preferred_brand,
            "budget_ceiling":     self.budget_ceiling,
            "budget_floor":       self.budget_floor,
            "purpose":            self.purpose,
            "color":              self.color,
            "size":               self.size,
            "gender":             self.gender,
            "occasion":           self.occasion,
            "storage":            self.storage,
            "ram":                self.ram,
            "rating":             self.rating,
            "situation_key":      self.situation_key,
            "situation_label":    self.situation_label,
            "pending_question":   self.pending_question,
            "pending_slot":       self.pending_slot,
            "filled_slots":       self.filled_slots,
            "asked_questions":    self.asked_questions,
            "last_keywords":      self.last_keywords,
            "shown_product_ids":  self.shown_product_ids,
            "rejected_ids":       self.rejected_ids,
            "interested_ids":     self.interested_ids,
            "not_found_count":    self.not_found_count,
            "preference_signals": self.preference_signals,
        }
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            shopping_active=data.get("shopping_active", False),
            current_stage=data.get("current_stage", "START"),
            current_goal=data.get("current_goal"),
            current_product=data.get("current_product"),
            preferred_category=data.get("preferred_category"),
            subcategory=data.get("subcategory"),
            preferred_brand=data.get("preferred_brand"),
            budget_ceiling=data.get("budget_ceiling"),
            budget_floor=data.get("budget_floor"),
            purpose=data.get("purpose"),
            color=data.get("color"),
            size=data.get("size"),
            gender=data.get("gender"),
            occasion=data.get("occasion"),
            storage=data.get("storage"),
            ram=data.get("ram"),
            rating=data.get("rating"),
            situation_key=data.get("situation_key"),
            situation_label=data.get("situation_label"),
            pending_question=data.get("pending_question"),
            pending_slot=data.get("pending_slot"),
            filled_slots=data.get("filled_slots", {}),
            asked_questions=data.get("asked_questions", []),
            last_keywords=data.get("last_keywords"),
            shown_product_ids=data.get("shown_product_ids", []),
            rejected_ids=data.get("rejected_ids", []),
            interested_ids=data.get("interested_ids", []),
            not_found_count=data.get("not_found_count", 0),
            preference_signals=data.get("preference_signals", []),
        )


# ── Session ────────────────────────────────────────────────────────────────────

@dataclass
class Session:
    session_id:  str
    history:     list[dict]    = field(default_factory=list)
    context:     SessionContext = field(default_factory=SessionContext)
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
                s.context = SessionContext.from_dict(data.get("context", {}))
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

    def get_context(self, session_id: str) -> SessionContext:
        with self._lock:
            s = self._get_session(session_id)
            if s is None:
                return SessionContext()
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
        """Reset ALL shopping-specific slots when the user switches category or goal.

        Clears: category, brand, budget, purpose, color, storage, ram, last_keywords,
        filled_slots, asked_questions, not_found_count.
        Preserves: session history, shown_product_ids, preference_signals.
        """
        with self._lock:
            s = self._get_session(session_id)
            if not s:
                return
            ctx = s.context
            
            ctx.shopping_active = False
            ctx.current_stage = "START"
            
            # Clear category + brand + product (prevents cross-session bleed)
            ctx.current_product = None
            ctx.preferred_category = None
            ctx.subcategory = None
            ctx.preferred_brand = None
            ctx.last_keywords = None
            
            # Clear budget
            ctx.budget_ceiling = None
            ctx.budget_floor = None
            
            # Clear intent/purpose signals
            ctx.purpose = None
            ctx.situation_key = None
            ctx.situation_label = None
            
            # Clear spec slots
            ctx.color = None
            ctx.size = None
            ctx.gender = None
            ctx.occasion = None
            ctx.storage = None
            ctx.ram = None
            
            # Reset slot tracking
            ctx.pending_question = None
            ctx.pending_slot = None
            ctx.filled_slots = {}
            ctx.asked_questions = []
            ctx.not_found_count = 0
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
