import { useEffect, useRef } from 'react'
import ChatMessage from './ChatMessage'
import ChatInput from './ChatInput'
import LoadingIndicator from './LoadingIndicator'
import ErrorBanner from './ErrorBanner'

export default function ChatWindow({ messages, isLoading, error, onSend, onDismissError }) {
  const feedRef = useRef(null)

  useEffect(() => {
    feedRef.current?.scrollTo({ top: feedRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, isLoading])

  return (
    <main className="chat-window">
      <div className="chat-window__feed" ref={feedRef}>
        {messages.map((message) => (
          <ChatMessage key={message.id} message={message} />
        ))}
        {isLoading && <LoadingIndicator />}
      </div>

      {error && <ErrorBanner message={error} onDismiss={onDismissError} />}

      <ChatInput onSend={onSend} disabled={isLoading} />
    </main>
  )
}
