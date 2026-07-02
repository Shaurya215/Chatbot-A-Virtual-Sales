import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import ProductShelf from './ProductShelf'

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user'

  return (
    <div className={`chat-message chat-message--${isUser ? 'user' : 'assistant'}`}>
      <div className="chat-message__bubble">
        {isUser ? (
          message.text
        ) : (
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.text}</ReactMarkdown>
        )}
      </div>
      {!isUser && message.products?.length > 0 && <ProductShelf products={message.products} />}
    </div>
  )
}
