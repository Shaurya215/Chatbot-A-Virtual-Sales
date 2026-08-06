export function getSessionId() {
  if (!window._pr_session_id) {
    window._pr_session_id = crypto.randomUUID()
  }
  return window._pr_session_id
}

export function newSessionId() {
  window._pr_session_id = crypto.randomUUID()
  return window._pr_session_id
}
