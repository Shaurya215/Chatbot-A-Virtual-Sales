const SESSION_KEY = 'pr_chatbot_session_id'

/**
 * Returns a stable session id for the lifetime of this browser tab.
 * Backed by sessionStorage so a page refresh keeps the same conversation
 * on the backend, but a new tab starts a fresh session.
 */
export function getSessionId() {
  let sessionId = sessionStorage.getItem(SESSION_KEY)
  if (!sessionId) {
    sessionId = crypto.randomUUID()
    sessionStorage.setItem(SESSION_KEY, sessionId)
  }
  return sessionId
}
