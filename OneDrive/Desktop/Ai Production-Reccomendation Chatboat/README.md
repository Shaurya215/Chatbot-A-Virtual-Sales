# Full-Stack AI Product Recommendation Chatbot

This project features a FastAPI backend with MongoDB and FAISS for vector search, along with LLM integration.

## Setup Instructions

### 1. Create and Activate Virtual Environment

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

### 2. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 3. Environment Variables
Copy `.env.example` to `.env` and configure your database settings.
