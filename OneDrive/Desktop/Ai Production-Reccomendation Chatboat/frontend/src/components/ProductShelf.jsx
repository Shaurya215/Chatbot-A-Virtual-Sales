import ProductCard from './ProductCard'

export default function ProductShelf({ products }) {
  return (
    <div className="product-shelf">
      <span className="product-shelf__label">
        {products.length} {products.length === 1 ? 'match' : 'matches'} found
      </span>
      <div className="product-shelf__track">
        {products.map((product, index) => (
          <ProductCard key={product.id ?? `${product.name}-${index}`} product={product} />
        ))}
      </div>
    </div>
  )
}
