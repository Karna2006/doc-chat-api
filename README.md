# DocChat API

Multi-tenant RAG backend. Upload PDFs, ask questions, get grounded answers.

```
POST /upload      → ingest a PDF into Pinecone
POST /query       → streaming or non-streaming RAG answer
GET  /health      → index stats + model info
DELETE /docs/{id} → remove a document
```

## Architecture

```
Client
  │
  ▼
FastAPI (main.py)
  ├── POST /upload  →  rag.ingest()
  │                      │
  │                   PyMuPDF → chunks → sentence-transformers
  │                      │                       │
  │                      └──── Pinecone upsert ──┘
  │                            namespace=user_id
  │
  └── POST /query  →  rag.stream_query()
                         │
                      Pinecone query
                        namespace=user_id
                        filter={doc_id: ...}
                         │
                      Gemini 1.5 Flash (streaming)
                         │
                      SSE → client
```

**Multi-tenancy model**
- Namespace (Pinecone) = user-level hard wall. User A cannot touch User B's data.
- Metadata filter (doc_id) = document-level scoping within a user.

## Quickstart

```bash
# 1. Clone / copy files
cp .env.example .env
# fill in PINECONE_API_KEY and GEMINI_API_KEY

# 2. Install
pip install -r requirements.txt

# 3. Run
cd app
uvicorn main:app --reload

# 4. Open docs
open http://localhost:8000/docs
```

## Docker

```bash
docker build -t dochat-api .
docker run -p 8000:8000 --env-file .env dochat-api
```

## Deploy to Railway

1. Push to GitHub
2. New project → Deploy from GitHub repo
3. Add env vars: `PINECONE_API_KEY`, `GEMINI_API_KEY`
4. Railway auto-detects the Dockerfile

## API usage

### Upload a PDF

```bash
curl -X POST http://localhost:8000/upload \
  -H "X-User-Id: user_alice" \
  -F "file=@contract.pdf"
```

```json
{
  "doc_id": "550e8400-e29b-41d4-a716-446655440000",
  "chunk_count": 47,
  "filename": "contract.pdf",
  "message": "Successfully ingested 47 chunks from 'contract.pdf'."
}
```

### Query (streaming)

```bash
curl -X POST http://localhost:8000/query \
  -H "X-User-Id: user_alice" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?", "doc_id": "550e8400-..."}'
```

Response is SSE: `data: <token>\n\n` per line.

### Query (non-streaming)

```bash
curl -X POST http://localhost:8000/query \
  -H "X-User-Id: user_alice" \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarise this doc", "doc_id": "...", "stream": false}'
```

```json
{
  "answer": "The document covers...",
  "sources": [
    {"doc_id": "...", "filename": "contract.pdf", "score": 0.742, "preview": "..."}
  ]
}
```

### Health check

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "index": "dochat-prod",
  "total_vectors": 1024,
  "namespaces": 3,
  "embed_model": "all-MiniLM-L6-v2",
  "llm_model": "gemini-1.5-flash",
  "uptime_s": 142.3
}
```

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `PINECONE_API_KEY` | Yes | — | From pinecone.io |
| `GEMINI_API_KEY` | Yes | — | From aistudio.google.com |
| `PINECONE_INDEX` | No | `dochat-prod` | Index name |
| `EMBED_MODEL` | No | `all-MiniLM-L6-v2` | Sentence transformer model |
| `EMBED_DIM` | No | `384` | Must match model output |
| `CHUNK_SIZE` | No | `300` | Characters per chunk |
| `CHUNK_OVERLAP` | No | `40` | Overlap between chunks |
| `TOP_K` | No | `3` | Chunks retrieved per query |
| `GEMINI_MODEL` | No | `gemini-1.5-flash` | Gemini model name |

## Running tests

```bash
# Start server first
cd app && uvicorn main:app &

# Run tests
pip install pytest
pytest tests/ -v
```

## Error responses

| Code | Condition |
|---|---|
| 400 | Non-PDF file, empty file |
| 404 | No chunks found for doc_id + user_id |
| 413 | File exceeds 20 MB |
| 422 | PDF extracted no text (scanned/image PDF) |
| 500 | Pinecone / Gemini internal error |
