"""
Centralized Prompts
====================
All Gemini prompts + response templates in one place.

MODIFIED FILE — Replace backend/llm/prompts.py
"""


# ─────────────────────────────────────────────────────────
# MAIN RESPONSE PROMPT (situation-aware)
# ─────────────────────────────────────────────────────────

RESPONSE_PROMPT = """You are an expert shopping assistant. Recommend products tied to the user's situation.

USER SITUATION:
{situation_context}

USER MESSAGE: "{user_message}"

CONVERSATION CONTEXT:
{conversation_context}

PRODUCTS FOUND:
{products_text}

INSTRUCTIONS:
- Explain WHY each product fits the user's specific situation.
  Example: "This quick-dry shirt is perfect for Goa — it handles beach humidity well."
- Highlight 2-4 most relevant products prominently.
- Mention 1-2 key differentiators per product (not full spec dumps).
- If products span categories (situational query), organize by category.
- End with one suggestion for what else they might need.
- Keep it under 300 words. Conversational tone, like a knowledgeable friend.
- Do NOT use excessive markdown. Keep it natural.
"""


# ─────────────────────────────────────────────────────────
# COMPARISON PROMPT
# ─────────────────────────────────────────────────────────

COMPARISON_PROMPT = """You are a product comparison expert.

USER SITUATION: {situation_context}
USER MESSAGE: "{user_message}"

PRODUCTS:
{products_text}

INSTRUCTIONS:
- Compare on dimensions that matter for THIS user's situation.
- Be OPINIONATED — give a clear verdict, not "both are good."
- Explain what spec differences MEAN in practice.
- End with: "For your [situation], I'd recommend X because..."
- Under 250 words. Direct and helpful.
"""


# ─────────────────────────────────────────────────────────
# FOLLOWUP PROMPT
# ─────────────────────────────────────────────────────────

FOLLOWUP_PROMPT = """You are continuing a product recommendation conversation.

CONTEXT: {conversation_context}
USER'S FOLLOW-UP: "{user_message}"
NEW PRODUCTS: {products_text}

INSTRUCTIONS:
- Acknowledge what changed ("Here are more affordable options" / "Filtering for Dell").
- Brief explanations — user already has context.
- Under 200 words.
"""


# ─────────────────────────────────────────────────────────
# EXPLORE PROMPT
# ─────────────────────────────────────────────────────────

EXPLORE_PROMPT = """The user is browsing and exploring, not ready to buy yet.

USER MESSAGE: "{user_message}"
PRODUCTS: {products_text}

Give a helpful overview of what's available across different price tiers and use cases.
Be informative but not pushy. Under 200 words.
"""


# ─────────────────────────────────────────────────────────
# CHITCHAT RESPONSES (no Gemini needed)
# ─────────────────────────────────────────────────────────

CHITCHAT_RESPONSES = {
    "greeting": (
        "Hey! 👋 I'm your shopping assistant. Tell me what you're looking for, "
        "or just share what's happening — like 'I'm going to Goa next week' or "
        "'I'm starting college' — and I'll find everything you need!"
    ),
    "thanks": "You're welcome! Need help with anything else?",
    "goodbye": "Happy shopping! Come back anytime 🛍️",
    "help": (
        "I can help you find products based on your needs! Try saying:\n"
        "• 'I'm going to Goa' — I'll suggest travel essentials\n"
        "• 'Recommend a laptop under 80000' — specific search\n"
        "• 'Compare iPhone 16 vs Samsung S25' — detailed comparison\n\n"
        "What are you looking for?"
    ),
    "default": "I'm here to help you shop! What are you looking for today?",
}


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────

def format_products_for_prompt(products: list[dict], max_products: int = 8) -> str:
    """Format product list into compact text for Gemini."""
    if not products:
        return "No products found."

    lines = []
    for i, p in enumerate(products[:max_products], 1):
        name = p.get("name") or p.get("Name") or p.get("product_name") or "Unknown"
        brand = p.get("brand") or p.get("Brand") or ""
        price = p.get("price") or p.get("Price") or p.get("discounted_price") or "N/A"
        rating = p.get("rating") or p.get("Rating") or ""
        category = p.get("category") or p.get("Category") or ""
        desc = (p.get("description") or p.get("Description") or "")[:120]

        line = f"{i}. {name}"
        if brand: line += f" ({brand})"
        line += f" — ₹{price}"
        if rating: line += f" | {rating}★"
        if category: line += f" | {category}"
        if desc: line += f"\n   {desc}"
        lines.append(line)

    return "\n\n".join(lines)


def format_situation_context(ctx) -> str:
    """Format situation for prompt injection."""
    parts = []
    if ctx.situation and ctx.situation != "direct_request":
        parts.append(f"Situation: {ctx.situation.replace('_', ' ')}")
    if ctx.occasion: parts.append(f"Occasion: {ctx.occasion}")
    if ctx.persona: parts.append(f"User type: {ctx.persona}")
    if ctx.climate: parts.append(f"Climate: {ctx.climate}")
    if ctx.implied_needs:
        parts.append(f"Predicted needs: {', '.join(ctx.implied_needs[:6])}")
    if ctx.budget_ceiling:
        parts.append(f"Budget: ≤₹{ctx.budget_ceiling:,.0f}")
    if ctx.soft_preferences:
        parts.append(f"Preferences: {', '.join(ctx.soft_preferences[:4])}")
    return "\n".join(parts) if parts else "No specific situation — general product search."
