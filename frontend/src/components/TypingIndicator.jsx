export default function TypingIndicator() {
  return (
    <div className="chat-message-wrapper chat-message-wrapper--assistant">
      <div className="chat-message-inner">
        <div className="chat-message__avatar chat-message__avatar--bot" aria-hidden="true">✦</div>
        <div className="chat-message__content">
          <div className="typing-indicator" role="status" aria-label="Assistant is thinking">
            <span className="typing-indicator__text">Thinking</span>
            <div className="typing-indicator__dots" aria-hidden="true">
              <span className="typing-indicator__dot" />
              <span className="typing-indicator__dot" />
              <span className="typing-indicator__dot" />
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
