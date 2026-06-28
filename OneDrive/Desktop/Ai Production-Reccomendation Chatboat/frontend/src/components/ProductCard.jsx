const PALETTE = ['#2B3A55', '#3C9D6B', '#B5572B', '#5B4B8A', '#1C7C8C', '#A6432B']

// Deterministic placeholder "image": no real product photos exist yet, so
// each card gets a stable colored tile + initials derived from its own
// name/category instead of a broken <img> or an external placeholder
// service call.
function colorForSeed(seed) {
  let hash = 0
  for (let i = 0; i < seed.length; i += 1) {
    hash = (hash * 31 + seed.charCodeAt(i)) >>> 0
  }
  return PALETTE[hash % PALETTE.length]
}

function initials(name) {
  if (!name) return '?'
  return name
    .split(' ')
    .filter(Boolean)
    .slice(0, 2)
    .map((word) => word[0].toUpperCase())
    .join('')
}

function formatPrice(price) {
  if (price === null || price === undefined) return 'Price unavailable'
  return new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(price)
}

function Stars({ rating }) {
  const value = typeof rating === 'number' ? rating : 0
  const fullStars = Math.round(value)
  return (
    <span className="product-card__stars" aria-label={`Rated ${value} out of 5`}>
      {Array.from({ length: 5 }, (_, i) => (
        <span key={i} className={i < fullStars ? 'is-filled' : ''}>
          ★
        </span>
      ))}
      <span className="product-card__rating-value">{value ? value.toFixed(1) : 'N/A'}</span>
    </span>
  )
}

export default function ProductCard({ product }) {
  const name = product.name || 'Unnamed product'
  const accent = colorForSeed(`${name}-${product.category || ''}`)

  return (
    <article className="product-card">
      <div className="product-card__image" style={{ background: accent }} aria-hidden="true">
        <span>{initials(name)}</span>
      </div>

      <div className="product-card__body">
        <div className="product-card__top">
          {product.category && <span className="product-card__badge">{product.category}</span>}
          <Stars rating={product.rating} />
        </div>

        <h3 className="product-card__name">{name}</h3>
        {product.brand && <p className="product-card__brand">{product.brand}</p>}

        {product.description && <p className="product-card__description">{product.description}</p>}

        <p className="product-card__price">{formatPrice(product.price)}</p>
      </div>
    </article>
  )
}
