"""
backend/llm/memory.py  [UPGRADED]
───────────────────────────────────
UPGRADE: Session now stores structured context alongside raw history.

New fields added to Session:
  - situation_key      : detected life situation ("beach_vacation", etc.)
  - budget_ceiling     : extracted max price for the session
  - budget_floor       : extracted min price for the session
  - preferred_category : category user has been focused on
  - preferred_brand    : brand preference stated this session
  - shown_product_ids  : IDs of all products shown (avoid repeats)
  - rejected_ids       : products user explicitly rejected
  - last_keywords      : last FAISS query (for "show more like this")
  - preference_signals : implicit signals ("cheaper", "premium", "lightweight")

WHY: Previously memory only stored raw text history.
  Follow-up queries like "show cheaper", "only Dell", "more like that"
  had no structured data to resolve against — they just re-queried everything.

Public API (fully backward compatible — no existing calls break)
──────────────────────────────────────────────────────────────────
  memory.get_history(session_id)                    → list[dict]  (unchanged)
  memory.add_turn(session_id, role, content)        → None        (unchanged)
  memory.clear_session(session_id)                  → None        (unchanged)
  memory.session_exists(session_id)                 → bool        (unchanged)
  memory.create_session()                           → str         (unchanged)

  NEW:
  memory.get_context(session_id)                    → SessionContext
  memory.update_context(session_id, **kwargs)       → None
  memory.add_shown_products(session_id, product_ids)→ None
  memory.add_preference_signal(session_id, signal)  → None
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional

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
    # Situation
    situation_key:      Optional[str]   = None
    situation_label:    Optional[str]   = None

    # Budget
    budget_ceiling:     Optional[float] = None    # max price ever stated
    budget_floor:       Optional[float] = None    # min price ever stated

    # Preferences
    preferred_category: Optional[str]   = None    # category focused on
    preferred_brand:    Optional[str]   = None    # brand preference stated
    last_keywords:      Optional[str]   = None    # last FAISS query used

    # Product tracking
    shown_product_ids:  list[str]       = field(default_factory=list)
    shown_products:     list[dict]      = field(default_factory=list)  # full objects for memory-aware comparison
    rejected_ids:       set             = field(default_factory=set)
    interested_ids:     list[str]       = field(default_factory=list)

    # Implicit signals accumulated across turns
    # Examples: "cheaper", "premium", "lightweight", "better battery"
    preference_signals: list[str]       = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "situation_key":      self.situation_key,
            "situation_label":    self.situation_label,
            "budget_ceiling":     self.budget_ceiling,
            "budget_floor":       self.budget_floor,
            "preferred_category": self.preferred_category,
            "preferred_brand":    self.preferred_brand,
            "last_keywords":      self.last_keywords,
            "shown_count":        len(self.shown_product_ids),
            "rejected_count":     len(self.rejected_ids),
            "preference_signals": self.preference_signals,
        }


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

    # ── Existing API (unchanged — backward compatible) ─────────────────────────

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        with self._lock:
            self._evict_expired()
            if len(self._sessions) >= MAX_SESSIONS:
                self._evict_oldest()
            self._sessions[session_id] = Session(session_id=session_id)
        logger.info("Session created: %s", session_id)
        return session_id

    def session_exists(self, session_id: str) -> bool:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None: return False
            if s.is_expired():
                del self._sessions[session_id]
                return False
            return True

    def get_history(self, session_id: str) -> list[dict]:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None or s.is_expired(): return []
            s.touch()
            return list(s.history)

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError(f"Invalid role '{role}'.")
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = Session(session_id=session_id)
            self._sessions[session_id].add_turn(role, content)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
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
        """Return the structured context for a session."""
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None or s.is_expired():
                return SessionContext()
            return s.context

    def update_context(self, session_id: str, **kwargs) -> None:
        """
        Update specific fields of the session context.
        Only provided kwargs are updated — others remain unchanged.

        Usage:
          memory.update_context(sid, budget_ceiling=80000, preferred_category="Laptop")
          memory.update_context(sid, situation_key="beach_vacation")
        """
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = Session(session_id=session_id)
            ctx = self._sessions[session_id].context

            for key, value in kwargs.items():
                if hasattr(ctx, key):
                    setattr(ctx, key, value)
                    logger.debug("Context updated: %s.%s = %s", session_id[:8], key, value)

    def add_shown_products(self, session_id: str, product_ids: list[str], product_objects: list[dict] | None = None) -> None:
        """Track which products have been shown to avoid repetition.
        product_objects: full product dicts — stored for memory-aware comparison resolution.
        """
        with self._lock:
            if session_id not in self._sessions:
                return
            ctx = self._sessions[session_id].context
            for pid in product_ids:
                if pid not in ctx.shown_product_ids:
                    ctx.shown_product_ids.append(pid)
            # Keep last 50 shown product IDs
            ctx.shown_product_ids = ctx.shown_product_ids[-50:]
            # Store full objects (for fuzzy name resolution in comparisons)
            if product_objects:
                for p in product_objects:
                    pid = str(p.get("_id") or p.get("id") or p.get("name", ""))
                    if not any(str(existing.get("_id") or existing.get("id") or existing.get("name","")) == pid
                               for existing in ctx.shown_products):
                        ctx.shown_products.append(p)
                # Keep last 20 shown product objects
                ctx.shown_products = ctx.shown_products[-20:]

    def add_preference_signal(self, session_id: str, signal: str) -> None:
        """
        Add an implicit preference signal.
        Examples: "cheaper", "premium", "lightweight", "better camera"
        """
        with self._lock:
            if session_id not in self._sessions:
                return
            ctx = self._sessions[session_id].context
            if signal not in ctx.preference_signals:
                ctx.preference_signals.append(signal)
                ctx.preference_signals = ctx.preference_signals[-10:]
                logger.debug("Preference signal added: %s → '%s'", session_id[:8], signal)

    def get_shown_ids(self, session_id: str) -> set[str]:
        """Return set of already-shown product IDs."""
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None:
                return set()
            return set(s.context.shown_product_ids)

    def get_shown_products(self, session_id: str) -> list[dict]:
        """Return full product objects shown in this session — used for
        memory-aware comparison (e.g. user says "compare razer book and acer"
        after seeing those products listed two turns ago)."""
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None:
                return []
            return list(s.context.shown_products)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _evict_expired(self) -> None:
        expired = [sid for sid, s in self._sessions.items() if s.is_expired()]
        for sid in expired:
            del self._sessions[sid]
        if expired:
            logger.info("Evicted %d expired session(s).", len(expired))

    def _evict_oldest(self) -> None:
        if not self._sessions:
            return
        oldest = min(self._sessions, key=lambda sid: self._sessions[sid].last_active)
        del self._sessions[oldest]
        logger.warning("Session limit hit — evicted oldest: %s", oldest)


memory = ConversationMemory()