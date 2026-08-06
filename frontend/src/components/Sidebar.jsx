import { useCallback } from 'react'

export default function Sidebar({
  isOpen,
  conversations,
  activeId,
  theme,
  onNewChat,
  onSelectConversation,
  onToggleTheme,
  onClose,
}) {
  return (
    <>
      {/* Mobile overlay */}
      {isOpen && (
        <div
          className="sidebar-overlay"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside className={`sidebar${isOpen ? ' is-open' : ''}`} aria-label="Navigation sidebar">
        {/* Brand */}
        <div className="sidebar__top">
          <div className="sidebar__brand">
            <div className="sidebar__brand-icon" aria-hidden="true">✦</div>
            <span className="sidebar__brand-name">ShopBot AI</span>
            <span className="sidebar__brand-badge">Beta</span>
          </div>

          {/* New Chat */}
          <button
            id="new-chat-btn"
            className="sidebar__new-chat"
            onClick={() => { onNewChat(); onClose?.() }}
            aria-label="Start a new conversation"
          >
            <span className="sidebar__new-chat-icon" aria-hidden="true">✏️</span>
            New Chat
          </button>
        </div>

        {/* History */}
        <p className="sidebar__section-label">Recent Chats</p>
        <nav className="sidebar__history" aria-label="Conversation history">
          {conversations.length === 0 ? (
            <p className="sidebar__history-empty">No previous chats yet</p>
          ) : (
            conversations.map((conv) => (
              <button
                key={conv.id}
                className={`sidebar__history-item${conv.id === activeId ? ' is-active' : ''}`}
                onClick={() => { onSelectConversation(conv.id); onClose?.() }}
                aria-current={conv.id === activeId ? 'page' : undefined}
                title={conv.preview}
              >
                <span className="sidebar__history-item-icon" aria-hidden="true">💬</span>
                <span className="sidebar__history-item-text">{conv.preview}</span>
              </button>
            ))
          )}
        </nav>

        {/* Footer */}
        <div className="sidebar__footer">
          <button
            id="theme-toggle-btn"
            className="sidebar__footer-btn"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
          >
            <span className="sidebar__footer-btn-icon" aria-hidden="true">
              {theme === 'dark' ? '☀️' : '🌙'}
            </span>
            {theme === 'dark' ? 'Light Mode' : 'Dark Mode'}
          </button>
        </div>
      </aside>
    </>
  )
}
