export default function LoadingIndicator() {
  return (
    <div className="chat-message chat-message--assistant" aria-live="polite">
      <div className="chat-message__bubble loading-indicator">
        <span className="loading-indicator__dot" />
        <span className="loading-indicator__dot" />
        <span className="loading-indicator__dot" />
      </div>
    </div>
  )
}
