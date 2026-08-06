import { useEffect, useRef } from 'react'
import ChatMessage from './ChatMessage'
import ChatInput from './ChatInput'
import TypingIndicator from './TypingIndicator'
import EmptyState from './EmptyState'
import ErrorBanner from './ErrorBanner'

export default function ChatWindow({
  messages,
  isLoading,
  error,
  onSend,
  onDismissError,
}) {
  const feedRef = useRef(null)
  const hasMessages = messages.length > 1 || (messages.length === 1 && messages[0].role === 'user')

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    const el = feedRef.current
    if (!el) return
    const isNearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 200
    if (isNearBottom || isLoading) {
      el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
    }
  }, [messages, isLoading])

  return (
    <main className="chat-window" id="chat-main" role="main">
      <div className="chat-window__feed" ref={feedRef} aria-live="polite" aria-label="Chat conversation">
        {!hasMessages ? (
          <EmptyState onSuggest={onSend} />
        ) : (
          messages.map((msg) => (
            <ChatMessage key={msg.id} message={msg} />
          ))
        )}
        {isLoading && <TypingIndicator />}
      </div>

      {error && (
        <ErrorBanner message={error} onDismiss={onDismissError} />
      )}

      <ChatInput onSend={onSend} disabled={isLoading} />
    </main>
  )
}
