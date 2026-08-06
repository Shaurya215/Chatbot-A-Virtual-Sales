import ProductCard from './ProductCard'

function SkeletonCard() {
  return (
    <div className="skeleton-card" aria-hidden="true">
      <div className="skeleton-card__img" />
      <div className="skeleton-card__body">
        <div className="skeleton skeleton-card__line skeleton-card__line--short" />
        <div className="skeleton skeleton-card__line skeleton-card__line--long" />
        <div className="skeleton skeleton-card__line skeleton-card__line--long" />
        <div className="skeleton skeleton-card__line skeleton-card__line--price" />
      </div>
    </div>
  )
}

export default function ProductShelf({ products, isLoading }) {
  if (isLoading) {
    return (
      <div className="product-shelf" aria-label="Loading products">
        <p className="product-shelf__label">Finding products...</p>
        <div className="product-shelf__track">
          <SkeletonCard />
          <SkeletonCard />
          <SkeletonCard />
        </div>
      </div>
    )
  }

  if (!products || products.length === 0) return null

  return (
    <div className="product-shelf">
      <p className="product-shelf__label">
        {products.length} product{products.length !== 1 ? 's' : ''} found
      </p>
      <div className="product-shelf__track" role="list" aria-label="Product recommendations">
        {products.map((p, i) => (
          <div key={p.id || p.name || i} role="listitem">
            <ProductCard product={p} />
          </div>
        ))}
      </div>
    </div>
  )
}
