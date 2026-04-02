# DocChat API - Complete Guide

A production-ready multi-tenant RAG (Retrieval-Augmented Generation) backend built with FastAPI, Pinecone, and Google Gemini. This guide covers concepts, setup, code explanation, and deployment.

---

## Table of Contents

1. [What is RAG?](#what-is-rag)
2. [Architecture Overview](#architecture-overview)
3. [Setup & Installation](#setup--installation)
4. [Running the Application](#running-the-application)
5. [Important Code Explanations](#important-code-explanations)
6. [API Endpoints](#api-endpoints)
7. [Deployment](#deployment)

---

## What is RAG?

### The Problem
Traditional language models have a knowledge cutoff date. They can't answer questions about:
- Your company's internal documents
- Recent events
- Private/sensitive information
- Real-time data

### The Solution: Retrieval-Augmented Generation (RAG)

**RAG = Retrieval + Generation**

```
User Question: "What's our refund policy?"
                    ↓
         ┌─ Retrieve relevant documents from vector DB
         │  (Find all chunks mentioning "refund")
         ├─ Embed user's question
         ├─ Find similar documents using similarity search
         │  (Cosine similarity in vector space)
         ↓
    Retrieved Context: "Refunds allowed within 30 days..."
                    ↓
         ┌─ Build prompt: Question + Retrieved Context
         ├─ Send to LLM (Gemini): "Answer using this context"
         ↓
    LLM Answer: "Yes, we allow refunds within 30 days..."
                    ↓
         Return answer + sources to user
```

### Key Concepts

**Word Embeddings**
- Convert text → numeric vectors (384 dimensions in our case)
- Similar text = similar vectors
- Example: "cat" and "dog" vectors are close together (both animals)

**Vector Database (Pinecone)**
- Stores millions of embeddings efficiently
- Performs fast similarity search
- Multi-tenant support via namespaces
- Example query: "Find top 3 vectors closest to [0.1, 0.2, ..., 0.384]"

**Multi-Tenancy**
- One index, multiple users
- User A's documents isolated from User B's
- Implementation: Pinecone namespaces + metadata filters

---

## Architecture Overview

### System Design

```
┌─────────────┐
│   Client    │
│  (Frontend) │
└──────┬──────┘
       │ HTTP POST /upload (PDF)
       │ HTTP POST /query (question)
       ↓
┌──────────────────────────────────────┐
│         FastAPI (main.py)            │
│  ┌────────────────────────────────┐  │
│  │ Route: POST /upload            │  │
│  │ Route: POST /query             │  │
│  │ Route: GET /health             │  │
│  │ Route: DELETE /docs/{doc_id}   │  │
│  └────────────────────────────────┘  │
└──────────┬──────────────────────────┘
           │ calls
           ↓
┌─────────────────────────────────────────────────┐
│           RAG Layer (rag.py)                    │
│  ┌─────────────────────────────────────────┐   │
│  │ Step 1: Extract text from PDF           │   │
│  │         (PyMuPDF - fitz)                │   │
│  ├─────────────────────────────────────────┤   │
│  │ Step 2: Split into chunks               │   │
│  │         (300 chars per chunk)           │   │
│  ├─────────────────────────────────────────┤   │
│  │ Step 3: Generate embeddings             │   │
│  │         (Sentence-Transformers)         │   │
│  ├─────────────────────────────────────────┤   │
│  │ Step 4: Store in vector DB              │   │
│  │         (Pinecone)                      │   │
│  └─────────────────────────────────────────┘   │
└────────┬──────────────────────────────────────┘
         │ 
    ┌────┴────────────────────┬──────────────┐
    ↓                         ↓              ↓
[Pinecone]          [Sentence-Transformers]  [Gemini API]
(Vector DB)         (Embedding Model)        (LLM)
```

### Data Flow

**Upload Flow:**
```
PDF File (bytes)
    ↓ [PyMuPDF]
Raw Text (full document)
    ↓ [RecursiveCharacterTextSplitter]
Chunks (300 chars each, with 40 char overlap)
    ↓ [Sentence-Transformers]
Embeddings (384-dim vectors)
    ↓
Pinecone (stored with metadata: user_id, doc_id, filename)
```

**Query Flow:**
```
Question String
    ↓ [Sentence-Transformers]
Question Embedding (384-dim vector)
    ↓
Pinecone (search within user's namespace)
    ↓
Retrieved Chunks (top 3 most similar)
    ↓ [Combine with prompt]
Context + Question → Gemini
    ↓
Streaming Response (tokens sent via SSE)
    ↓
Client receives live answer
```

---

## Setup & Installation

### Prerequisites
- Python 3.11+
- pip (Python package manager)
- Git (optional, for version control)

### Step 1: Get API Keys

**Google Gemini API:**
1. Go to https://aistudio.google.com/app/apikeys
2. Sign in with your Google account
3. Create a new API key
4. Copy the key

**Pinecone Vector Database:**
1. Go to https://www.pinecone.io
2. Create a free account
3. Create a new index named `dochat-prod`
4. Copy your API key
5. Note your environment (usually `us-east1-aws`)

### Step 2: Clone or Copy Project Files

```bash
# If using git
git clone <your-repo-url>
cd project-folder

# Or copy the provided files manually
```

### Step 3: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate

# Verify activation (you should see (venv) at start of terminal)
```

### Step 4: Configure Environment Variables

```bash
# Copy template to actual config
cp .env.example .env

# Edit .env file with your favorite editor:
# - Set GEMINI_API_KEY=your-key-from-step-1
# - Set PINECONE_API_KEY=your-key-from-step-1
# - Leave others as default
```

### Step 5: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# Verify installation
pip list | grep -E "fastapi|pinecone|sentence-transformers|pymupdf"
```

---

## Running the Application

### Option 1: Local Development (Recommended for Learning)

```bash
# Navigate to app directory
cd app

# Start development server with auto-reload
uvicorn main:app --reload

# You should see:
# INFO:     Uvicorn running on http://127.0.0.1:8000
# INFO:     Application startup complete
```

### Option 2: Docker (Production-like)

```bash
# Build image
docker build -t dochat-api .

# Run container
docker run -p 8000:8000 --env-file .env dochat-api

# Container runs on http://localhost:8000
```

### Option 3: Production Deployment

```bash
# Using Gunicorn (production ASGI server)
pip install gunicorn

cd app
gunicorn main:app -w 1 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

**Note:** `--workers 1` is important because our embedding model is a singleton loaded once. Multiple workers = multiple model copies = high memory usage.

### Testing the API

**Option 1: Swagger UI (Interactive)**
```
Open: http://localhost:8000/docs
Try endpoints directly in the UI
```

**Option 2: cURL (Command Line)**
```bash
# Health check
curl http://localhost:8000/health

# Upload PDF
curl -X POST http://localhost:8000/upload \
  -H "X-User-Id: user-123" \
  -F "file=@myfile.pdf"

# Query
curl -X POST http://localhost:8000/query \
  -H "X-User-Id: user-123" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

**Option 3: Python Tests**
```bash
# Run test suite
pip install pytest requests

pytest tests/ -v

# You should see 13 tests passing
```

---

## Important Code Explanations

### 1. Main Entry Point (app/main.py)

#### The Lifespan Context Manager
```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy models once at startup, never per-request."""
    log.info("=== DocChat API starting up ===")
    init_rag()  # Initialize RAG singleton once
    log.info("=== Ready to serve ===")
    yield  # App server runs here
    log.info("=== DocChat API shutting down ===")

app = FastAPI(lifespan=lifespan)
```

**Why this matters:**
- Models (embeddings, LLM client) are expensive to load
- Load once at startup = fast requests later
- Singleton pattern = one instance shared across all requests

#### User ID Dependency Injection
```python
async def get_user_id(
    x_user_id: Annotated[Optional[str], Header()] = None
) -> str:
    """Extract user from X-User-Id header, fallback to 'dev_user'."""
    return (x_user_id or "dev_user").strip()

UserIdDep = Annotated[str, Depends(get_user_id)]

# Usage in route:
@app.post("/upload")
async def upload_pdf(user_id: UserIdDep, file: UploadFile):
    # user_id is automatically injected
    # Easy to change to JWT auth later
```

**Why this matters:**
- Every request knows which user it belongs to
- Single point to change auth logic (now: headers, later: JWT, OIDC, etc.)
- Dependency injection is FastAPI's pattern for code reuse

### 2. PDF Ingestion (app/rag.py - ingest method)

```python
async def ingest(
    self,
    pdf_bytes: bytes,
    filename: str,
    user_id: str,
) -> IngestResult:
    """Ingest a PDF: extract → chunk → embed → upsert into Pinecone."""
    doc_id = str(uuid.uuid4())  # Unique ID for this document

    # Extract text and split into chunks
    chunks = await asyncio.to_thread(
        self._extract_and_chunk, pdf_bytes, filename
    )
    if not chunks:
        raise EmptyDocumentError(f"No text extracted from '{filename}'.")

    # Generate embeddings in parallel
    vectors = await asyncio.to_thread(self._embed, chunks)
    
    # Store in Pinecone (with user_id namespace for isolation)
    await asyncio.to_thread(
        self._upsert, chunks, vectors, doc_id, filename, user_id
    )

    return IngestResult(doc_id=doc_id, chunk_count=len(chunks), filename=filename)
```

**Why this matters:**
- `asyncio.to_thread()` prevents blocking the event loop
- CPU-heavy operations (PDF parsing, embedding) run in background threads
- Async/await = handle multiple requests simultaneously
- Returns `doc_id` so user can reference this PDF in queries

#### Text Extraction
```python
def _extract_and_chunk(self, pdf_bytes: bytes, filename: str) -> list[str]:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        text = "\n".join(page.get_text() for page in doc)  # Extract all text

    chunks = self._splitter.split_text(text)  # Split with overlap
    return chunks
```

**Why chunks matter:**
- Embedding models have token limits
- Overlap (40 chars) preserves context between chunks
- Example: 10,000 char PDF → 35 chunks of 300 chars each
- Each chunk maintains nearby context via overlap

#### Embedding Storage
```python
def _upsert(self, chunks, vectors, doc_id, filename, user_id, batch=100):
    records = [
        (
            f"{doc_id}_{i}",  # Unique ID per chunk
            vectors[i],       # 384-dimensional vector
            {
                "user_id": user_id,           # For namespace isolation
                "doc_id": doc_id,             # For document-level filtering
                "filename": filename,
                "chunk_text": chunks[i],      # Used in response
                "chunk_idx": i,               # Which chunk this is
                "char_count": len(chunks[i]),
            },
        )
        for i in range(len(chunks))
    ]
    
    # Upsert in batches (Pinecone optimization)
    for start in range(0, len(records), batch):
        self._index.upsert(
            vectors=records[start : start + batch],
            namespace=user_id  # Hard isolation between users
        )
```

**Why this matters:**
- Metadata stored with vectors enables filtering
- `namespace=user_id` = User A cannot see User B's documents
- Batch insertion = faster than one-by-one
- Chunk index = can reconstruct document order if needed

### 3. Query with Streaming (app/rag.py - stream_query method)

```python
async def stream_query(
    self,
    question: str,
    user_id: str,
    doc_id: Optional[str] = None,
    top_k: int = TOP_K,
) -> AsyncIterator[str]:
    """Stream answer tokens as Server-Sent Events."""
    
    # Retrieve relevant chunks (filtered by user_id)
    hits = await asyncio.to_thread(
        self._retrieve, question, user_id, doc_id, top_k
    )
    if not hits:
        yield "data: [ERROR] No relevant content found in this document.\n\n"
        return

    # Build context from top chunks
    context = "\n\n---\n\n".join(h.text for h in hits)
    
    # Combine with prompt
    prompt = _build_prompt(question, context)
    # Becomes: "Answer using ONLY this context... [CONTEXT] Question: [Q]"

    # Stream Gemini response via queue bridge
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    def _stream_to_queue() -> None:
        try:
            for chunk in self._llm.generate_content(prompt, stream=True):
                if chunk.text:
                    queue.put_nowait(chunk.text)  # Add token to queue
        finally:
            queue.put_nowait(None)  # Sentinel = done

    # Run blocking streaming in executor
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _stream_to_queue)

    # Yield each token as SSE format
    while True:
        token = await queue.get()
        if token is None:
            break
        yield f"data: {token}\n\n"  # Server-Sent Event format
```

**Why this matters:**
- `_retrieve()` searches Pinecone with user_id filter (security)
- Queue bridges between Gemini's sync streaming and FastAPI's async
- SSE format (`data: <token>\n\n`) = browser auto-handles streaming
- Client sees tokens arriving live, not entire response at once

#### Retrieval Logic (Finding Relevant Chunks)
```python
def _retrieve(self, question: str, user_id: str, doc_id: Optional[str], top_k: int):
    # Convert question to embedding
    q_vec = self._embedder.encode([question])[0].tolist()
    
    # Build filter (only this user's data)
    meta_filter: dict = {"user_id": {"$eq": user_id}}
    if doc_id:
        meta_filter["doc_id"] = {"$eq": doc_id}  # Optional: single document
    
    # Search Pinecone
    res = self._index.query(
        vector=q_vec,           # Search vector
        top_k=3,                # Find top 3 most similar
        namespace=user_id,      # Only this user's namespace
        filter=meta_filter,     # Security: user can only access own docs
        include_metadata=True   # Return stored chunk text
    )
    
    return [
        RetrievedChunk(
            text=m.metadata["chunk_text"],
            score=round(m.score, 4),  # 0.0 to 1.0, high = more similar
            doc_id=m.metadata["doc_id"],
            filename=m.metadata["filename"],
            chunk_idx=m.metadata["chunk_idx"],
        )
        for m in res.matches
    ]
```

**Why this matters:**
- Cosine similarity scoring (0.0-1.0) = how relevant is chunk
- `namespace=user_id` = enforced isolation
- `filter=` = additional security layer
- Returns metadata so we can tell user where answer came from

### 4. HTTP Route Example (app/main.py - query endpoint)

```python
@app.post("/query")
async def query(req: QueryRequest, user_id: UserIdDep):
    """Streaming or non-streaming RAG query."""
    log.info("Query  user=%s  q='%s'", user_id, req.question[:60])

    if req.stream:
        # Streaming mode (SSE)
        async def event_generator():
            try:
                async for chunk in get_rag().stream_query(
                    question=req.question,
                    user_id=user_id,
                    doc_id=req.doc_id,
                    top_k=req.top_k,
                ):
                    yield chunk
            except RAGError as exc:
                yield f"data: [ERROR] {exc}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # Nginx optimization
            },
        )

    # Non-streaming mode (return full JSON)
    result = await get_rag().query(
        question=req.question,
        user_id=user_id,
        doc_id=req.doc_id,
        top_k=req.top_k,
    )

    return QueryResponse(
        answer=result.answer,
        sources=[
            {
                "doc_id": s.doc_id,
                "filename": s.filename,
                "score": s.score,
                "preview": s.text[:120] + "…",
            }
            for s in result.sources
        ],
    )
```

**Why this matters:**
- Dependency injection provides `user_id` automatically
- Error handling maps RAG exceptions to HTTP status codes
- Streaming returns tokens live, non-streaming waits for complete answer
- Response includes sources so user knows where answer came from

### 5. Singleton Pattern (app/rag.py - bottom)

```python
_rag_instance: Optional[PineconeRAG] = None

def get_rag() -> PineconeRAG:
    """Return the app-wide singleton. Call init_rag() first."""
    if _rag_instance is None:
        raise RuntimeError("RAG not initialised.")
    return _rag_instance

def init_rag() -> PineconeRAG:
    """Create and cache the singleton. Called once from FastAPI lifespan."""
    global _rag_instance
    _rag_instance = PineconeRAG()
    return _rag_instance
```

**Why this matters:**
- One embedding model loaded once = efficient memory use
- All requests share same Pinecone connection = fast
- Multiple instances = high memory, slow startup
- Lifespan calls `init_rag()` once, routes call `get_rag()`

---

## API Endpoints

### 1. Health Check
```bash
curl http://localhost:8000/health

Response:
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

### 2. Upload PDF
```bash
curl -X POST http://localhost:8000/upload \
  -H "X-User-Id: user_alice" \
  -F "file=@document.pdf"

Response:
{
  "doc_id": "550e8400-e29b-41d4-a716-446655440000",
  "chunk_count": 47,
  "filename": "document.pdf",
  "message": "Successfully ingested 47 chunks from 'document.pdf'."
}
```

### 3. Query (Streaming)
```bash
curl -X POST http://localhost:8000/query \
  -H "X-User-Id: user_alice" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the refund policy?",
    "doc_id": "550e8400-e29b-41d4-a716-446655440000",
    "stream": true,
    "top_k": 3
  }'

Response (Server-Sent Events):
data: Our
data: refund
data: policy
data: allows
data: returns
...
```

### 4. Query (Non-streaming)
```bash
curl -X POST http://localhost:8000/query \
  -H "X-User-Id: user_alice" \
  -d '{
    "question": "Summarize the document",
    "stream": false
  }'

Response:
{
  "answer": "This document covers our company's refund policy, which allows returns within 30 days...",
  "sources": [
    {
      "doc_id": "550e8400-e29b-41d4-a716-446655440000",
      "filename": "document.pdf",
      "score": 0.8521,
      "preview": "Refunds allowed within 30 days of purchase..."
    }
  ]
}
```

### 5. Delete Document
```bash
curl -X DELETE http://localhost:8000/docs/550e8400-e29b-41d4-a716-446655440000 \
  -H "X-User-Id: user_alice"

Response:
{
  "doc_id": "550e8400-e29b-41d4-a716-446655440000",
  "deleted_chunks": 47,
  "message": "Deleted 47 chunks for doc_id='550e8400-...'."
}
```

---

## Deployment

### Option 1: Docker (Recommended for Simplicity)

```bash
# 1. Build image
docker build -t dochat-api .

# 2. Run locally
docker run -p 8000:8000 --env-file .env dochat-api

# 3. Deploy to cloud (example: Railway)
# Push to GitHub → Railway auto-deploys on push
# Add environment variables in Railway dashboard
```

### Option 2: Heroku

```bash
# 1. Create Procfile
echo "web: uvicorn app.main:app --host 0.0.0.0 --port \$PORT" > Procfile

# 2. Deploy
git push heroku main

# 3. Set environment variables
heroku config:set GEMINI_API_KEY=xxx
heroku config:set PINECONE_API_KEY=yyy
```

### Option 3: Manual VPS/EC2

```bash
# SSH into server
ssh user@your-server.com

# Clone code
git clone <your-repo>
cd project

# Setup
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Create .env with production keys
nano .env

# Run with Gunicorn (production ASGI)
pip install gunicorn
cd app
gunicorn main:app -w 1 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

# Use systemd to restart on reboot
# (Use nginx as reverse proxy for SSL/TLS)
```

### Option 4: Kubernetes

```yaml
# deploy.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: dochat-api
spec:
  replicas: 3  # Scale horizontally (multiple replicas)
  template:
    spec:
      containers:
      - name: api
        image: dochat-api:latest
        ports:
        - containerPort: 8000
        env:
        - name: GEMINI_API_KEY
          valueFrom:
            secretKeyRef:
              name: api-secrets
              key: gemini
        - name: PINECONE_API_KEY
          valueFrom:
            secretKeyRef:
              name: api-secrets
              key: pinecone
```

```bash
# Deploy
kubectl apply -f deploy.yaml
```

### Production Checklist

- [ ] Set `GEMINI_API_KEY` and `PINECONE_API_KEY` in environment
- [ ] Set `--workers 1` (embedding model is not thread-safe with multiple workers)
- [ ] Use Gunicorn or equivalent
- [ ] Add nginx reverse proxy with SSL/TLS
- [ ] Set up monitoring/logging (e.g., Sentry, DataDog)
- [ ] Add rate limiting (FastAPI + SlowAPI)
- [ ] Use JWT or OIDC instead of X-User-Id header
- [ ] Add request signing for security
- [ ] Set up backups for Pinecone vectors
- [ ] Add CORS restrictions (not `allow_origins=["*"]`)

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'pinecone'"
```bash
pip install pinecone  # Install missing dependency
```

### "RuntimeError: RAG not initialised"
- Ensure `init_rag()` is called in lifespan before routes are accessed
- Check that `.env` file exists with valid API keys

### "No vectors found" after upload
- Wait 30-60 seconds for Pinecone to index
- Check that `PINECONE_INDEX` matches your index name
- Verify PDF contains extractable text (not image/scanned)

### "Streaming response very slow"
- Remove `X-Accel-Buffering: no` if not using Nginx
- Check network latency to Pinecone/Gemini APIs
- Consider caching embeddings for frequently used queries

### "Out of memory" errors
- Ensure `--workers 1` is set (not multiple workers)
- Reduce `TOP_K` to retrieve fewer chunks
- Reduce `CHUNK_SIZE` for smaller chunks
- Disable `show_progress_bar=False` in embedding

---

## Next Steps

1. **Setup**: Follow "Setup & Installation"
2. **Test**: Run `pytest tests/ -v`
3. **Explore**: Upload a PDF, query it via Swagger UI at `/docs`
4. **Understand**: Read code in `app/rag.py` and `app/main.py`
5. **Deploy**: Choose deployment option above
6. **Scale**: Add authentication, rate limiting, monitoring

---

## References

- **FastAPI**: https://fastapi.tiangolo.com
- **Pinecone**: https://docs.pinecone.io
- **Google Gemini**: https://ai.google.dev
- **Sentence Transformers**: https://www.sbert.net
- **RAG Concepts**: https://aws.amazon.com/what-is/retrieval-augmented-generation/

---

**Created**: March 30, 2026  
**Version**: 1.0.0  
**Status**: Production Ready
