import Header from './components/Header'
import ChatWindow from './components/ChatWindow'
import { useChat } from './hooks/useChat'

export default function App() {
  const { messages, isLoading, error, submitMessage, dismissError } = useChat()

  return (
    <div className="app-shell">
      <Header />
      <ChatWindow
        messages={messages}
        isLoading={isLoading}
        error={error}
        onSend={submitMessage}
        onDismissError={dismissError}
      />
    </div>
  )
}
