# Chat with PDF

A REST API that lets you upload a PDF and ask questions about its content using RAG (Retrieval-Augmented Generation).

## How it works

1. Upload a PDF — it gets chunked, embedded, and stored in a local ChromaDB vector store
2. Ask a question — relevant chunks are retrieved and passed to Llama 3.1 (via Groq) to generate an answer

## Tech Stack

- **FastAPI** — API framework
- **LangChain** — document loading, splitting, retrieval
- **ChromaDB** — local vector store
- **HuggingFace** (`all-MiniLM-L6-v2`) — embeddings
- **Groq** (`llama-3.1-8b-instant`) — LLM

## Setup

**1. Clone and install dependencies**
```bash
git clone <repo-url>
cd chat-with-pdf
uv sync
```

**2. Add your Groq API key to `.env`**
```
GROQ_API_KEY=your_key_here
```
Get a free key at [console.groq.com](https://console.groq.com)

**3. Run the server**
```bash
uv run uvicorn app.main:app --reload
```

## API Endpoints

### `POST /uploadfile`
Upload a PDF to process and store in the vector database.

**Request:** `multipart/form-data` with a `file` field

**Response:**
```json
{
  "pages": 3,
  "chunks": 12,
  "first_chunk": "...",
  "metadata": { "source": "uploads/file.pdf", "page": 0 }
}
```

### `POST /chat`
Ask a question about the uploaded PDF.

**Request:**
```json
{ "question": "What are the key skills mentioned?" }
```

**Response:**
```json
{
  "question": "What are the key skills mentioned?",
  "answer": "..."
}
```

### `GET /`
Health check — returns `{"Hello": "World"}`
