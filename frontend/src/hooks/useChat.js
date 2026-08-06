import { useCallback, useState, useRef } from 'react'
import { sendMessage, ChatApiError } from '../api/chatApi'
import { getSessionId, newSessionId } from '../utils/session'

let messageIdCounter = 0
const nextId = () => `msg-${++messageIdCounter}-${Date.now()}`

const WELCOME_MESSAGE = {
  id: nextId(),
  role: 'assistant',
  text: "Hi! I'm your AI shopping assistant. Tell me what you're looking for — a brand, product, budget, or use case — and I'll find the best options from our catalog.",
  products: [],
  timestamp: Date.now(),
}

/**
 * Owns the entire chat state: messages, loading, error, conversation history,
 * new chat, and theme. Backend communication is through api/chatApi.js only.
 */
export function useChat() {
  const [messages, setMessages] = useState([WELCOME_MESSAGE])
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState(null)
  const [theme, setTheme] = useState('dark')
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [conversations, setConversations] = useState([])
  const [activeConvId, setActiveConvId] = useState(null)

  const sessionIdRef = useRef(getSessionId())

  // ── Submit a message ─────────────────────────────────────────────────────────
  const submitMessage = useCallback(
    async (text) => {
      const trimmed = text.trim()
      if (!trimmed || isLoading) return

      const userMsg = {
        id: nextId(),
        role: 'user',
        text: trimmed,
        products: [],
        timestamp: Date.now(),
      }

      setError(null)
      setMessages((prev) => [...prev, userMsg])
      setIsLoading(true)

      try {
        const { reply, products, intent } = await sendMessage(sessionIdRef.current, trimmed)
        const botMsg = {
          id: nextId(),
          role: 'assistant',
          text: reply,
          products: products || [],
          intent: intent || '',
          timestamp: Date.now(),
        }
        setMessages((prev) => [...prev, botMsg])

        // Update conversation history sidebar
        setConversations((prev) => {
          const existing = prev.find((c) => c.id === sessionIdRef.current)
          if (existing) {
            return prev.map((c) =>
              c.id === sessionIdRef.current ? { ...c, preview: trimmed.slice(0, 40) } : c,
            )
          }
          return [
            { id: sessionIdRef.current, preview: trimmed.slice(0, 40) },
            ...prev.slice(0, 19), // keep max 20 conversations
          ]
        })
        setActiveConvId(sessionIdRef.current)
      } catch (err) {
        const fallback =
          err instanceof ChatApiError
            ? err.message
            : 'Something went wrong. Please try again.'
        setError(fallback)
      } finally {
        setIsLoading(false)
      }
    },
    [isLoading],
  )

  // ── New chat ─────────────────────────────────────────────────────────────────
  const startNewChat = useCallback(() => {
    sessionIdRef.current = newSessionId()
    setActiveConvId(null)
    setMessages([{ ...WELCOME_MESSAGE, id: nextId(), timestamp: Date.now() }])
    setError(null)
    setIsLoading(false)
  }, [])

  // ── Select a past conversation (UI only — history is on server) ──────────────
  const selectConversation = useCallback((convId) => {
    // For now, just switch the active highlight
    setActiveConvId(convId)
  }, [])

  // ── Toggle theme ─────────────────────────────────────────────────────────────
  const toggleTheme = useCallback(() => {
    setTheme((t) => {
      const next = t === 'dark' ? 'light' : 'dark'
      document.documentElement.setAttribute('data-theme', next)
      return next
    })
  }, [])

  const dismissError = useCallback(() => setError(null), [])
  const toggleSidebar = useCallback(() => setSidebarOpen((s) => !s), [])
  const closeSidebar = useCallback(() => setSidebarOpen(false), [])

  return {
    messages,
    isLoading,
    error,
    theme,
    sidebarOpen,
    conversations,
    activeConvId,
    submitMessage,
    startNewChat,
    selectConversation,
    toggleTheme,
    toggleSidebar,
    closeSidebar,
    dismissError,
  }
}
