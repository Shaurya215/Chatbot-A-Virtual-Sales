import { useState, useCallback } from 'react'

const SUGGESTIONS = [
  '🔥 Samsung Galaxy S25 Ultra',
  '💻 Laptop for coding under ₹70k',
  '📱 iPhone 16 Pro Max',
  '👟 Nike running shoes',
  '🎮 Gaming setup under ₹1 lakh',
  '💄 Skincare for oily skin',
]

export default function EmptyState({ onSuggest }) {
  return (
    <div className="empty-state">
      <div className="empty-state__icon-wrap">🛍️</div>
      <div>
        <h1 className="empty-state__title">Your AI Shopping Assistant</h1>
        <p className="empty-state__subtitle">
          Tell me what you're looking for — a brand, category, budget, or use case —
          and I'll find the best products from our catalog instantly.
        </p>
      </div>
      <div className="empty-state__suggestions">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            className="empty-state__chip"
            onClick={() => onSuggest(s.replace(/^.{2}\s/, ''))}
          >
            {s}
          </button>
        ))}
      </div>
    </div>
  )
}
