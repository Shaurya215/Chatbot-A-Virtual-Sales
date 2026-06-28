"""
Response Generator + 3-Tier Fallback
======================================
Generates situation-aware explanations using Gemini.
If Gemini fails → structured fallback from product data.
If no products → helpful redirect with suggestions.

NEVER returns empty. NEVER crashes.

MODIFIED FILE — Replace backend/llm/responder.py
"""

import re
import logging
from .context import EnrichedContext, context_summary_for_llm
from .prompts import (
    RESPONSE_PROMPT, COMPARISON_PROMPT, FOLLOWUP_PROMPT, EXPLORE_PROMPT,
    CHITCHAT_RESPONSES, format_products_for_prompt, format_situation_context,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# CHITCHAT (zero cost)
# ─────────────────────────────────────────────────────────

def _chitchat_response(ctx: EnrichedContext) -> str:
    ml = ctx.raw_message.lower().strip()
    if any(w in ml for w in ["hi", "hello", "hey", "hii", "good morning", "good evening", "good afternoon"]):
        return CHITCHAT_RESPONSES["greeting"]
    elif any(w in ml for w in ["thank", "thanks", "thx"]):
        return CHITCHAT_RESPONSES["thanks"]
    elif any(w in ml for w in ["bye", "goodbye", "see you"]):
        return CHITCHAT_RESPONSES["goodbye"]
    elif any(w in ml for w in ["help", "what can you do", "how does this work"]):
        return CHITCHAT_RESPONSES["help"]
    return CHITCHAT_RESPONSES["default"]


# ─────────────────────────────────────────────────────────
# GEMINI RESPONSE
# ─────────────────────────────────────────────────────────

async def _gemini_response(ctx: EnrichedContext, gemini_client) -> str | None:
    """Generate response using Gemini with the right prompt for the intent."""
    products_text = format_products_for_prompt(ctx.ranked_results or ctx.final_products)
    sit_context = format_situation_context(ctx)
    conv_context = context_summary_for_llm(ctx)

    # Pick the right prompt
    prompt_map = {
        "COMPARE": COMPARISON_PROMPT,
        "FOLLOWUP": FOLLOWUP_PROMPT,
        "EXPLORE": EXPLORE_PROMPT,
    }
    template = prompt_map.get(ctx.intent, RESPONSE_PROMPT)

    # Build prompt (templates use different vars)
    try:
        prompt = template.format(
            situation_context=sit_context,
            user_message=ctx.raw_message,
            conversation_context=conv_context,
            products_text=products_text,
        )
    except KeyError:
        # Some templates don't have all fields
        prompt = RESPONSE_PROMPT.format(
            situation_context=sit_context,
            user_message=ctx.raw_message,
            conversation_context=conv_context,
            products_text=products_text,
        )

    try:
        response = await gemini_client.generate(prompt)
        ctx.gemini_calls += 1
        return response.strip() if response else None
    except Exception as e:
        logger.error(f"Gemini response failed: {e}")
        return None


# ─────────────────────────────────────────────────────────
# FALLBACK TIER 1: Structured response without Gemini
# ─────────────────────────────────────────────────────────

def _structured_fallback(ctx: EnrichedContext) -> str:
    """Build a useful response from product data alone."""
    products = ctx.ranked_results or ctx.final_products or []
    if not products:
        return _empty_fallback(ctx)

    parts = []

    # Situation acknowledgment
    if ctx.situation and ctx.situation != "direct_request":
        sit = ctx.situation.replace("_", " ")
        parts.append(f"For your {sit}, here are some recommendations:\n")
    elif ctx.hard_constraints.get("category"):
        parts.append(f"Here are {ctx.hard_constraints['category']} options for you:\n")
    else:
        parts.append("Here are some products matching your search:\n")

    for i, p in enumerate(products[:6], 1):
        name = p.get("name") or p.get("Name") or p.get("product_name") or "Product"
        brand = p.get("brand") or p.get("Brand") or ""
        price = p.get("price") or p.get("Price") or p.get("discounted_price") or "N/A"
        rating = p.get("rating") or p.get("Rating") or ""

        line = f"{i}. {name}"
        if brand: line += f" by {brand}"
        line += f" — ₹{price}"
        if rating: line += f" ({rating}★)"
        parts.append(line)

    # Suggest more needs
    if ctx.implied_needs:
        already_covered = " ".join(parts).lower()
        remaining = [n for n in ctx.implied_needs if n.lower() not in already_covered]
        if remaining[:3]:
            parts.append(f"\nYou might also want: {', '.join(remaining[:3])}")

    return "\n".join(parts)


# ─────────────────────────────────────────────────────────
# FALLBACK TIER 2/3: No products found
# ─────────────────────────────────────────────────────────

def _empty_fallback(ctx: EnrichedContext) -> str:
    """Helpful response when no products match."""
    hc = ctx.hard_constraints

    if hc:
        constraints = []
        if hc.get("price_max"): constraints.append(f"under ₹{hc['price_max']:,.0f}")
        if hc.get("category"): constraints.append(f"in {hc['category']}")
        if hc.get("brand_exclusion"): constraints.append(f"excluding {', '.join(hc['brand_exclusion'])}")

        if constraints:
            return (
                f"I couldn't find products matching all your criteria ({', '.join(constraints)}). "
                f"Would you like me to:\n"
                f"• Expand the budget range slightly\n"
                f"• Look at alternative brands\n"
                f"• Search related categories"
            )

    if ctx.situation:
        sit = ctx.situation.replace("_", " ")
        needs = ", ".join(ctx.implied_needs[:4]) if ctx.implied_needs else "related items"
        return (
            f"I understand you're preparing for {sit}. "
            f"I couldn't find specific products right now, but you might want: {needs}. "
            f"Which category interests you most?"
        )

    return (
        "I couldn't find products matching your search right now. "
        "Could you tell me more about what you need — like your budget, "
        "preferred brands, or what you'll use it for?"
    )


# ─────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────

async def generate_response(ctx: EnrichedContext, gemini_client=None) -> EnrichedContext:
    """
    Generate final response. NEVER empty. NEVER crashes.
    
    Flow:
    1. CHITCHAT → static response (0 API calls)
    2. Clarification needed → ask question
    3. Has products + Gemini → situation-aware explanation
    4. Gemini fails → structured fallback from product data
    5. No products → helpful redirect
    """
    # CHITCHAT
    if ctx.intent == "CHITCHAT":
        ctx.response_text = _chitchat_response(ctx)
        return ctx

    # Clarification
    if ctx.should_clarify and ctx.clarification_question:
        ctx.response_text = ctx.clarification_question
        return ctx

    products = ctx.ranked_results or ctx.final_products or []

    # Try Gemini
    if products and gemini_client:
        response = await _gemini_response(ctx, gemini_client)
        if response:
            ctx.response_text = response
            return ctx

    # Fallbacks
    ctx.fallback_used = True
    if not ctx.fallback_tier:
        ctx.fallback_tier = 1 if products else 3

    ctx.response_text = _structured_fallback(ctx) if products else _empty_fallback(ctx)
    return ctx
