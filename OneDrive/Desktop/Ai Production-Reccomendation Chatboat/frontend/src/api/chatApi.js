/**
 * INTEGRATION NOTE: this assumes routes/chat.py exposes
 *   POST /api/v1/chat   body: { session_id, message }
 *   response: { reply, products, intent }
 * matching backend/llm/pipeline.py's run_pipeline() return shape from
 * Phase 8. Adjust the request/response shape below if your actual route
 * wraps it differently (e.g. { data: { ... } }).
 *
 * Requests go to a relative path by default so they work through the Vite
 * dev proxy (see vite.config.js) or a production reverse proxy. Set
 * VITE_API_BASE_URL to call the backend by absolute URL instead - in that
 * case the FastAPI app needs CORS enabled for the frontend's origin.
 */

const BASE_URL = import.meta.env.VITE_API_BASE_URL || ''
const CHAT_ENDPOINT = `${BASE_URL}/api/v1/chat`

export class ChatApiError extends Error {
  constructor(message, status) {
    super(message)
    this.name = 'ChatApiError'
    this.status = status
  }
}

export async function sendMessage(sessionId, message) {
  let response
  try {
    response = await fetch(CHAT_ENDPOINT, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, message }),
    })
  } catch {
    throw new ChatApiError(
      'Could not reach the recommendation service. Check your connection and try again.',
      0,
    )
  }

  if (!response.ok) {
    let detail = ''
    try {
      const body = await response.json()
      detail = body.detail || body.message || ''
    } catch {
      // Response body wasn't JSON - fall through to the generic message below.
    }
    throw new ChatApiError(
      detail || `The recommendation service returned an error (${response.status}).`,
      response.status,
    )
  }

  const data = await response.json()
  return {
    reply: data.response ?? data.reply ?? '',
    products: Array.isArray(data.products) ? data.products : [],
    intent: data.intent ?? null,
  }
}
