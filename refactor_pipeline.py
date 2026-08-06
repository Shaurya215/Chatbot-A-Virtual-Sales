import sys
import re

file_path = r"c:\Users\shaur\OneDrive\Desktop\Ai Production-Reccomendation Chatboat\backend\llm\pipeline.py"

with open(file_path, "r", encoding="utf-8") as f:
    content = f.read()

# 1. Replace Imports
content = content.replace(
    "from backend.llm.memory import SessionContext, memory",
    "from app.services.session_manager import session_manager, SessionSchema"
)

# 2. Update _check_completeness signature
content = content.replace(
    "ctx: SessionContext,",
    "ctx: SessionSchema,"
)

# 3. Inside _check_completeness, add follow-up count limit
target = "slots_needed = _SLOTS_REQUIRED.get(cat, {})"
replacement = """    if ctx.followup_count >= 2:
        return None
        
    slots_needed = _SLOTS_REQUIRED.get(cat, {})"""
content = content.replace(target, replacement)

# 4. Replace memory.update_context with session_manager.update_session
content = content.replace("memory.update_context", "session_manager.update_session")
content = content.replace("purpose=extracted.purpose", '{"purpose": extracted.purpose}')
content = content.replace("purpose=extracted.use_case", '{"purpose": extracted.use_case}')
content = content.replace("filled_slots=filled", '{"filled_slots": filled}')

# 5. Fix _check_completeness asking loop
old_ask = """    for slot, question in slots_needed.items():
        if not filled.get(slot):
            logger.info(f"Missing slot: {slot} — asking static question")
            return question"""

new_ask = """    for slot, question in slots_needed.items():
        if not filled.get(slot):
            if not session_manager.has_question_been_asked(session_id, question):
                logger.info(f"Missing slot: {slot} — asking static question")
                session_manager.mark_question_asked(session_id, question)
                session_manager.increment_followup_count(session_id)
                return question"""
content = content.replace(old_ask, new_ask)

# 6. Fix _no_results_response
content = content.replace("ctx: SessionContext", "ctx: SessionSchema")

# 7. Replace memory.get_history and memory.get_context
content = content.replace("history = memory.get_history(session_id)", "history = session_manager.get_session(session_id).history")
content = content.replace("ctx: SessionContext = memory.get_context(session_id)", "ctx: SessionSchema = session_manager.get_session(session_id)")
content = content.replace("ctx = memory.get_context(session_id)", "ctx = session_manager.get_session(session_id)")

# 8. Fix preference signals
old_pref = """    for sig in _detect_preference_signals(message):
        memory.add_preference_signal(session_id, sig)"""
new_pref = """    for sig in _detect_preference_signals(message):
        if sig not in ctx.preference_signals:
            ctx.preference_signals.append(sig)
            session_manager.update_session(session_id, {"preference_signals": ctx.preference_signals[-10:]})"""
content = content.replace(old_pref, new_pref)

# 9. Fix topic switch
old_switch = """    if extracted.category and ctx.preferred_category:
        if extracted.category.lower() != ctx.preferred_category.lower():
            logger.info(
                f"Category switch: {ctx.preferred_category} → {extracted.category}. "
                "Resetting category-specific slots."
            )
            memory.clear_category_slots(session_id)
            ctx = memory.get_context(session_id)  # refresh"""

new_switch = """    if extracted.category:
        session_manager.reset_if_new_shopping_topic(session_id, extracted.category)
        ctx = session_manager.get_session(session_id)"""
content = content.replace(old_switch, new_switch)

# 10. Fix kwargs to dict in update_context calls later
old_updates = """    if updates:
        memory.update_context(session_id, **updates)"""
new_updates = """    if updates:
        session_manager.update_session(session_id, updates)"""
content = content.replace(old_updates, new_updates)

# 11. Fix add_shown_products
old_shown = """    memory.add_shown_products(session_id, [p.get("id", "") for p in merged])"""
new_shown = """    new_ids = [p.get("id", "") for p in merged]
    for pid in new_ids:
        if pid not in ctx.shown_product_ids:
            ctx.shown_product_ids.append(pid)
    session_manager.update_session(session_id, {"shown_product_ids": ctx.shown_product_ids[-50:]})"""
content = content.replace(old_shown, new_shown)

# 12. Fix _save_turn
old_save_turn = """def _save_turn(session_id: str, message: str, response: str):
    memory.add_turn(session_id, "user", message)
    memory.add_turn(session_id, "assistant", response)"""
new_save_turn = """def _save_turn(session_id: str, message: str, response: str):
    session_manager.append_history(session_id, "user", message)
    session_manager.append_history(session_id, "assistant", response)"""
content = content.replace(old_save_turn, new_save_turn)

with open(file_path, "w", encoding="utf-8") as f:
    f.write(content)

print("Pipeline refactoring complete.")
