import { useEffect } from 'react'
import Sidebar from './components/Sidebar'
import ChatWindow from './components/ChatWindow'
import { useChat } from './hooks/useChat'

export default function App() {
  const {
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
  } = useChat()

  // Apply theme to root element on mount
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
  }, [theme])

  return (
    <div className="app-layout" id="app-root">
      {/* Sidebar */}
      <Sidebar
        isOpen={sidebarOpen}
        conversations={conversations}
        activeId={activeConvId}
        theme={theme}
        onNewChat={startNewChat}
        onSelectConversation={selectConversation}
        onToggleTheme={toggleTheme}
        onClose={closeSidebar}
      />

      {/* Main content */}
      <div className="main-content">
        {/* Mobile-only top bar */}
        <header className="mobile-header" role="banner">
          <button
            id="mobile-menu-btn"
            className="mobile-header__menu-btn"
            onClick={toggleSidebar}
            aria-label="Open menu"
            aria-expanded={sidebarOpen}
            aria-controls="sidebar"
          >
            ☰
          </button>
          <span className="mobile-header__title">ShopBot AI</span>
          <button
            id="mobile-new-chat-btn"
            className="mobile-header__menu-btn"
            onClick={startNewChat}
            aria-label="New chat"
          >
            ✏️
          </button>
        </header>

        {/* Chat */}
        <ChatWindow
          messages={messages}
          isLoading={isLoading}
          error={error}
          onSend={submitMessage}
          onDismissError={dismissError}
        />
      </div>
    </div>
  )
}
