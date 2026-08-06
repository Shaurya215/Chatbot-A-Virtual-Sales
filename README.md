# 🛍️ AI Product Recommendation Chatbot — Virtual Sales Assistant

A full-stack AI-powered virtual sales assistant that uses natural language to understand customer intent and recommend relevant products in real time.

---

## 🚀 Features

- 🤖 **Conversational AI** — Chat-based product discovery using LLMs (Groq / Gemini)
- 🔍 **Semantic Search** — Vector search powered by Qdrant for accurate product matching
- 🧠 **Intent Detection** — Understands user goals, slot-filling, and multi-turn memory
- 🛒 **Product Recommendations** — Ranked results based on context and user preferences
- ⚡ **Fast API Backend** — Built with FastAPI + MongoDB
- 🎨 **React Frontend** — Clean chat UI built with Vite + React

---

## 🗂️ Project Structure

```
├── backend/
│   ├── app.py                  # FastAPI app entry point
│   ├── config.py               # Configuration & env vars
│   ├── database.py             # MongoDB connection
│   ├── qdrant_indexer.py       # Qdrant vector indexer
│   ├── qdrant_search.py        # Semantic search logic
│   ├── llm/                    # LLM pipeline modules
│   │   ├── pipeline.py         # Main orchestration pipeline
│   │   ├── intent.py           # Intent classification
│   │   ├── extractor.py        # Entity extraction
│   │   ├── memory.py           # Conversation memory
│   │   ├── responder.py        # Response generation
│   │   ├── ranker.py           # Product ranking
│   │   └── providers/          # LLM providers (Groq, Gemini)
│   ├── routes/                 # API routes (chat, search, semantic)
│   └── services/               # Entity normalizer, slot filler, etc.
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/         # Chat UI components
│   │   ├── hooks/useChat.js    # Chat state management
│   │   └── api/chatApi.js      # API calls
│   └── vite.config.js
├── dataset/                    # Product datasets (JSON)
├── tests/                      # Unit & pipeline tests
├── migration/                  # Data migration scripts
└── .env.example                # Environment variable template
```

---

## ⚙️ Tech Stack

| Layer       | Technology                          |
|-------------|--------------------------------------|
| Backend     | Python, FastAPI, Uvicorn             |
| Database    | MongoDB (products & sessions)        |
| Vector DB   | Qdrant (semantic search)             |
| LLM         | Groq (LLaMA), Google Gemini          |
| Embeddings  | Sentence Transformers                |
| Frontend    | React, Vite, JavaScript              |
| Cache       | Redis                                |

---

## 🛠️ Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/Shaurya215/Chatbot-A-Virtual-Sales.git
cd Chatbot-A-Virtual-Sales
```

### 2. Create & Activate Virtual Environment

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Backend Dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Configure Environment Variables

Copy the example env file and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env` with:
```env
MONGO_URI=mongodb://localhost:27017
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
QDRANT_HOST=localhost
QDRANT_PORT=6333
```

### 5. Run the Backend

```bash
cd backend
uvicorn app:app --reload
```

Backend will be live at: `http://localhost:8000`

### 6. Run the Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend will be live at: `http://localhost:5173`

---

## 🔌 API Endpoints

| Method | Endpoint         | Description                   |
|--------|------------------|-------------------------------|
| POST   | `/chat`          | Send a message to the chatbot |
| GET    | `/search`        | Keyword product search        |
| POST   | `/semantic`      | Semantic vector search        |

---

## 🧪 Running Tests

```bash
pytest tests/
```

---

## 📦 Dataset

Product data is stored in `dataset/products.json` and indexed into MongoDB + Qdrant on startup. To reindex:

```bash
python backend/qdrant_indexer.py
```

---

## 👤 Author

**Shaurya** — [GitHub @Shaurya215](https://github.com/Shaurya215)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
