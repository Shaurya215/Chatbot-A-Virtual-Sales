import { useState, useCallback } from 'react'

export default function ChatInput({ onSend, disabled }) {
  const [value, setValue] = useState('')

  const handleSubmit = useCallback(
    (e) => {
      e.preventDefault()
      const trimmed = value.trim()
      if (!trimmed || disabled) return
      onSend(trimmed)
      setValue('')
    },
    [value, disabled, onSend],
  )

  const handleKeyDown = useCallback(
    (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        handleSubmit(e)
      }
    },
    [handleSubmit],
  )

  // Auto-grow textarea
  const handleChange = useCallback((e) => {
    setValue(e.target.value)
    const el = e.target
    el.style.height = 'auto'
    el.style.height = Math.min(el.scrollHeight, 160) + 'px'
  }, [])

  return (
    <div className="chat-input-area">
      <form className="chat-input" onSubmit={handleSubmit}>
        <textarea
          id="chat-input-field"
          className="chat-input__field"
          value={value}
          onChange={handleChange}
          onKeyDown={handleKeyDown}
          placeholder="Ask for a product, brand, budget, or comparison..."
          rows={1}
          disabled={disabled}
          aria-label="Type your message"
          autoComplete="off"
          spellCheck="true"
        />
        <button
          type="submit"
          id="chat-send-btn"
          className="chat-input__send"
          disabled={disabled || !value.trim()}
          aria-label="Send message"
          title="Send (Enter)"
        >
          ↑
        </button>
      </form>
      <p className="chat-input__hint">
        Press Enter to send · Shift+Enter for new line
      </p>
    </div>
  )
}
