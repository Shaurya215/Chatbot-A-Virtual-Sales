import { useState } from 'react'

// Category → gradient class + emoji mapping
const CATEGORY_META = {
  mobile:   { cls: 'mobile',  emoji: '📱' },
  laptop:   { cls: 'laptop',  emoji: '💻' },
  fashion:  { cls: 'fashion', emoji: '👗' },
  fitness:  { cls: 'fitness', emoji: '💪' },
  gaming:   { cls: 'gaming',  emoji: '🎮' },
  beauty:   { cls: 'beauty',  emoji: '✨' },
  cosmetics:{ cls: 'beauty',  emoji: '💄' },
}

function getCategoryMeta(category) {
  const key = (category || '').toLowerCase()
  for (const [k, v] of Object.entries(CATEGORY_META)) {
    if (key.includes(k)) return v
  }
  return { cls: 'default', emoji: '🛍️' }
}

function formatINR(price) {
  if (price == null) return '—'
  return new Intl.NumberFormat('en-IN', {
    maximumFractionDigits: 0,
  }).format(price)
}

function Stars({ rating }) {
  const val = typeof rating === 'number' ? Math.min(5, Math.max(0, rating)) : 0
  const full = Math.round(val)
  return (
    <div className="product-card__rating">
      <span className="product-card__stars" aria-hidden="true">
        {'★'.repeat(full)}{'☆'.repeat(5 - full)}
      </span>
      <span className="product-card__rating-val">{val ? val.toFixed(1) : '—'}</span>
    </div>
  )
}

export default function ProductCard({ product }) {
  const [isExpanded, setIsExpanded] = useState(false)
  const name = product.name || 'Unknown Product'
  const meta = getCategoryMeta(product.category)
  const initials = name
    .split(' ')
    .filter(Boolean)
    .slice(0, 2)
    .map((w) => w[0].toUpperCase())
    .join('')

  return (
    <article className="product-card" aria-label={name}>
      {/* Header with gradient background */}
      <div className="product-card__header">
        <div className={`product-card__header-bg product-card__header-bg--${meta.cls}`} aria-hidden="true" />
        <div className="product-card__initials" aria-hidden="true">
          {initials || meta.emoji}
        </div>
      </div>

      {/* Body */}
      <div className="product-card__body">
        <div className="product-card__meta">
          {product.category && (
            <span className="product-card__badge">{product.category}</span>
          )}
          <Stars rating={product.rating} />
        </div>

        <h3 className="product-card__name">{name}</h3>
        {product.brand && (
          <p className="product-card__brand">by {product.brand}</p>
        )}

        <div className="product-card__price">
          <span className="product-card__price-symbol">₹</span>
          {product.price != null ? formatINR(product.price) : 'N/A'}
        </div>

        {isExpanded && (
          <div className="product-card__details" style={{ marginTop: '12px', fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
            {product.description && <p style={{ marginBottom: '12px', lineHeight: '1.4' }}>{product.description}</p>}
            
            {product.specs && Object.keys(product.specs).length > 0 && (
              <div style={{ marginBottom: '12px' }}>
                <strong style={{ display: 'block', marginBottom: '4px', color: 'var(--text-primary)' }}>Specifications:</strong>
                <ul style={{ paddingLeft: '20px', margin: 0 }}>
                  {Object.entries(product.specs).map(([k, v]) => (
                    <li key={k}><strong>{k}:</strong> {Array.isArray(v) ? v.join(', ') : v}</li>
                  ))}
                </ul>
              </div>
            )}
            
            {product.tags && product.tags.length > 0 && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '12px' }}>
                {product.tags.map((tag) => (
                  <span key={tag} style={{ background: 'var(--bg-tertiary)', padding: '4px 10px', borderRadius: '16px', fontSize: '0.8rem', color: 'var(--text-primary)', border: '1px solid var(--border-color)' }}>
                    {tag}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        <button
          className="product-card__cta"
          onClick={() => setIsExpanded(!isExpanded)}
          aria-label={isExpanded ? 'Hide Details' : `View ${name}`}
          style={{ marginTop: '16px' }}
        >
          {isExpanded ? 'Hide Details ↑' : 'View Product →'}
        </button>
      </div>
    </article>
  )
}
