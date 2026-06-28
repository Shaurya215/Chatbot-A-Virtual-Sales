import ProductShelf from './ProductShelf'

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user'

  return (
    <div className={`chat-message chat-message--${isUser ? 'user' : 'assistant'}`}>
      <div className="chat-message__bubble">{message.text}</div>
      {!isUser && message.products?.length > 0 && <ProductShelf products={message.products} />}
    </div>
  )
}
