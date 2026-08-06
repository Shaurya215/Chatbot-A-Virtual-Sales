import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import ProductShelf from './ProductShelf'

function formatTime(ts) {
  if (!ts) return ''
  try {
    return new Date(ts).toLocaleTimeString('en-IN', {
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return ''
  }
}

function formatINR(price) {
  if (price == null) return '—'
  return '₹' + new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 }).format(price)
}

function Stars({ rating }) {
  const val = typeof rating === 'number' ? Math.min(5, Math.max(0, rating)) : 0
  const full = Math.round(val)
  return (
    <span style={{ color: '#f59e0b', fontSize: '0.85rem' }}>
      {'★'.repeat(full)}{'☆'.repeat(5 - full)} {val ? val.toFixed(1) : '—'}
    </span>
  )
}

// ── Side-by-side comparison table ───────────────────────────────────────────
function ComparisonView({ products }) {
  if (!products || products.length < 2) return null
  const [a, b] = products

  const rows = [
    { label: '💰 Price',    va: formatINR(a.price),    vb: formatINR(b.price) },
    { label: '⭐ Rating',   va: <Stars rating={a.rating} />, vb: <Stars rating={b.rating} /> },
    { label: '🏷️ Brand',   va: a.brand || '—',         vb: b.brand || '—' },
    { label: '📂 Category', va: a.category || '—',      vb: b.category || '—' },
  ]

  // Add specs rows that exist on either product
  const allSpecKeys = new Set([
    ...Object.keys(a.specs || {}),
    ...Object.keys(b.specs || {}),
  ])
  ;['RAM', 'Storage', 'Processor', 'Battery', 'Display', 'GPU', 'OS'].forEach((k) => {
    if (allSpecKeys.has(k)) {
      rows.push({
        label: `🔧 ${k}`,
        va: (a.specs || {})[k] || '—',
        vb: (b.specs || {})[k] || '—',
      })
    }
  })

  const cardStyle = {
    background: 'var(--bg-secondary, #1e1e2e)',
    border: '1px solid var(--border-color, #3a3a5c)',
    borderRadius: '16px',
    overflow: 'hidden',
    marginTop: '12px',
    width: '100%',
  }

  const headerStyle = (color) => ({
    background: color,
    padding: '14px 16px',
    fontWeight: '700',
    fontSize: '0.95rem',
    color: '#fff',
    textAlign: 'center',
  })

  const cellStyle = {
    padding: '10px 14px',
    borderBottom: '1px solid var(--border-color, #3a3a5c)',
    fontSize: '0.88rem',
    color: 'var(--text-primary, #e0e0e0)',
    verticalAlign: 'top',
  }

  const labelStyle = {
    ...cellStyle,
    color: 'var(--text-secondary, #9a9ab0)',
    fontWeight: '600',
    whiteSpace: 'nowrap',
    width: '28%',
  }

  return (
    <div style={cardStyle} role="table" aria-label="Product comparison">
      {/* Header row */}
      <div style={{ display: 'grid', gridTemplateColumns: '28% 1fr 1fr' }}>
        <div style={{ ...headerStyle('#2d2d4e'), borderRight: '1px solid #3a3a5c' }}>Spec</div>
        <div style={{ ...headerStyle('#5b21b6'), borderRight: '1px solid #3a3a5c', borderLeft: '1px solid #3a3a5c' }}>
          {a.name?.split(' ').slice(0, 3).join(' ') || 'Product A'}
        </div>
        <div style={{ ...headerStyle('#1d4ed8') }}>
          {b.name?.split(' ').slice(0, 3).join(' ') || 'Product B'}
        </div>
      </div>

      {/* Data rows */}
      {rows.map((row, i) => (
        <div
          key={i}
          style={{
            display: 'grid',
            gridTemplateColumns: '28% 1fr 1fr',
            background: i % 2 === 0 ? 'transparent' : 'rgba(255,255,255,0.02)',
          }}
          role="row"
        >
          <div style={labelStyle}>{row.label}</div>
          <div style={{ ...cellStyle, borderRight: '1px solid var(--border-color, #3a3a5c)' }}>{row.va}</div>
          <div style={cellStyle}>{row.vb}</div>
        </div>
      ))}

      {/* Verdict footer */}
      <div style={{
        display: 'grid', gridTemplateColumns: '28% 1fr 1fr',
        background: 'rgba(91,33,182,0.15)',
        borderTop: '2px solid var(--border-color, #3a3a5c)',
      }}>
        <div style={{ ...labelStyle, color: 'var(--text-primary, #e0e0e0)', fontWeight: '700' }}>
          💡 Price
        </div>
        <div style={{ ...cellStyle, fontWeight: '700', color: (a.price || 0) <= (b.price || 0) ? '#34d399' : 'var(--text-primary,#e0e0e0)' }}>
          {(a.price || 0) <= (b.price || 0) ? '✅ Cheaper' : formatINR(a.price)}
        </div>
        <div style={{ ...cellStyle, fontWeight: '700', color: (b.price || 0) < (a.price || 0) ? '#34d399' : 'var(--text-primary,#e0e0e0)' }}>
          {(b.price || 0) < (a.price || 0) ? '✅ Cheaper' : formatINR(b.price)}
        </div>
      </div>
    </div>
  )
}

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user'
  const isCompare = message.intent === 'COMPARE' || message.intent === 'Comparison'

  return (
    <div className={`chat-message-wrapper chat-message-wrapper--${isUser ? 'user' : 'assistant'}`}>
      <div className="chat-message-inner">
        {/* Bot avatar */}
        {!isUser && (
          <div
            className="chat-message__avatar chat-message__avatar--bot"
            aria-hidden="true"
            title="ShopBot AI"
          >
            ✦
          </div>
        )}

        <div className={`chat-message__content chat-message--${isUser ? 'user' : 'assistant'}`}>
          {/* Message bubble */}
          <div className="chat-message__bubble">
            {isUser ? (
              <span>{message.text}</span>
            ) : (
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {message.text}
              </ReactMarkdown>
            )}
          </div>

          {/* Comparison table — shown for COMPARE intent with 2+ products */}
          {!isUser && isCompare && message.products?.length >= 2 && (
            <ComparisonView products={message.products} />
          )}

          {/* Normal product shelf — for all non-compare intents */}
          {!isUser && !isCompare && message.products?.length > 0 && (
            <ProductShelf products={message.products} />
          )}

          {/* Timestamp */}
          {message.timestamp && (
            <span className="chat-message__timestamp" aria-label="Message time">
              {formatTime(message.timestamp)}
            </span>
          )}
        </div>

        {/* User avatar */}
        {isUser && (
          <div
            className="chat-message__avatar chat-message__avatar--user"
            aria-hidden="true"
            title="You"
          >
            👤
          </div>
        )}
      </div>
    </div>
  )
}
