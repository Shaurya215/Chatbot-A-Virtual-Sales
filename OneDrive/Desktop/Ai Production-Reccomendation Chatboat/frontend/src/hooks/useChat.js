import { useCallback, useState } from 'react'
import { sendMessage, ChatApiError } from '../api/chatApi'
import { getSessionId } from '../utils/session'

let messageIdCounter = 0
const nextId = () => `msg-${++messageIdCounter}-${Date.now()}`

const WELCOME_MESSAGE = {
  id: nextId(),
  role: 'assistant',
  text:
    "Hi! Tell me what you're shopping for - a category, brand, budget, or use case - and I'll find some options for you.",
  products: [],
}

/**
 * Owns the chat conversation for the session: message history, the
 * in-flight loading state, and the last error (if any). Talks to the
 * backend through api/chatApi.js only - no fetch() calls live here.
 */
export function useChat() {
  const [messages, setMessages] = useState([WELCOME_MESSAGE])
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState(null)

  const sessionId = getSessionId()

  const submitMessage = useCallback(
    async (text) => {
      const trimmed = text.trim()
      if (!trimmed || isLoading) return

      setError(null)
      setMessages((prev) => [
        ...prev,
        { id: nextId(), role: 'user', text: trimmed, products: [] },
      ])
      setIsLoading(true)

      try {
        const { reply, products } = await sendMessage(sessionId, trimmed)
        setMessages((prev) => [
          ...prev,
          { id: nextId(), role: 'assistant', text: reply, products },
        ])
      } catch (err) {
        const fallbackText =
          err instanceof ChatApiError
            ? err.message
            : 'Something went wrong while getting your recommendations. Please try again.'
        setError(fallbackText)
      } finally {
        setIsLoading(false)
      }
    },
    [isLoading, sessionId],
  )

  const dismissError = useCallback(() => setError(null), [])

  return { messages, isLoading, error, submitMessage, dismissError }
}
