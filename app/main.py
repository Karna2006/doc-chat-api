"""
main.py — FastAPI application.

Endpoints
---------
GET  /health          → index stats, model info
POST /upload          → ingest a PDF into Pinecone
POST /query           → streaming RAG answer (SSE)
DELETE /docs/{doc_id} → remove a document (bonus)
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated, Optional

from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import rag as rag_module
from rag import (
    DocumentNotFoundError,
    EmptyDocumentError,
    RAGError,
    get_rag,
    init_rag,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy models once at startup, never per-request."""
    log.info("=== DocChat API starting up ===")
    init_rag()           # loads embedding model + connects Pinecone
    log.info("=== Ready to serve ===")
    yield
    log.info("=== DocChat API shutting down ===")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="DocChat API",
    description="Multi-tenant RAG backend — upload PDFs, ask questions.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # lock to your frontend domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    doc_id:      str  = Field(..., description="Unique ID for this document")
    chunk_count: int  = Field(..., description="Number of chunks stored")
    filename:    str  = Field(..., description="Original filename")
    message:     str  = Field(..., description="Human-readable status")

class QueryRequest(BaseModel):
    question: str           = Field(..., min_length=1, max_length=2000,
                                    description="The question to ask")
    doc_id:   Optional[str] = Field(None,
                                    description="Scope to a specific doc. "
                                                "Omit to search all user docs.")
    top_k:    int           = Field(3, ge=1, le=10,
                                    description="Number of chunks to retrieve")
    stream:   bool          = Field(True,
                                    description="Stream tokens (SSE) or return full answer")

class QueryResponse(BaseModel):
    answer:  str
    sources: list[dict]

class HealthResponse(BaseModel):
    status:        str
    index:         str
    total_vectors: int
    namespaces:    int
    embed_model:   str
    llm_model:     str
    uptime_s:      float

class DeleteResponse(BaseModel):
    doc_id:        str
    deleted_chunks: int
    message:       str

# ---------------------------------------------------------------------------
# Dependency: resolve user_id from header
# ---------------------------------------------------------------------------

_START_TIME = time.time()

async def get_user_id(
    x_user_id: Annotated[Optional[str], Header()] = None
) -> str:
    """
    In production replace this with real auth (e.g. decode a JWT).
    For now we read the X-User-Id header and fall back to 'dev_user'.
    """
    return (x_user_id or "dev_user").strip()

UserIdDep = Annotated[str, Depends(get_user_id)]

# ---------------------------------------------------------------------------
# Error handler helper
# ---------------------------------------------------------------------------

def _rag_error_to_http(exc: RAGError) -> HTTPException:
    if isinstance(exc, EmptyDocumentError):
        return HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    if isinstance(exc, DocumentNotFoundError):
        return HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc))
    return HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["system"],
)
async def health() -> HealthResponse:
    """Returns Pinecone index stats and model info."""
    stats = get_rag().health()
    return HealthResponse(
        status="ok",
        uptime_s=round(time.time() - _START_TIME, 1),
        **stats,
    )


@app.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a PDF",
    tags=["documents"],
)
async def upload_pdf(
    user_id: UserIdDep,
    file:    UploadFile = File(..., description="PDF file to ingest"),
) -> UploadResponse:
    """
    Accepts a PDF, chunks and embeds it, stores vectors in Pinecone.

    - Send `X-User-Id` header to scope the document to a specific user.
    - Returns a `doc_id` — pass this to `/query` to scope retrieval.
    """
    # ── Validation ────────────────────────────────────────────────────
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted. Make sure the file has a .pdf extension.",
        )

    MAX_BYTES = 20 * 1024 * 1024  # 20 MB
    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the 20 MB limit ({len(pdf_bytes) // 1024 // 1024} MB received).",
        )
    if len(pdf_bytes) == 0:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # ── Ingest ────────────────────────────────────────────────────────
    log.info("Upload request  user=%s  file=%s  size=%d B",
             user_id, file.filename, len(pdf_bytes))
    try:
        result = await get_rag().ingest(
            pdf_bytes=pdf_bytes,
            filename=file.filename,
            user_id=user_id,
        )
    except RAGError as exc:
        raise _rag_error_to_http(exc) from exc
    except Exception as exc:
        log.exception("Unexpected error during ingest")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during ingestion. Please try again.",
        ) from exc

    return UploadResponse(
        doc_id=result.doc_id,
        chunk_count=result.chunk_count,
        filename=result.filename,
        message=f"Successfully ingested {result.chunk_count} chunks from '{result.filename}'.",
    )


@app.post(
    "/query",
    summary="Ask a RAG question",
    tags=["rag"],
    responses={
        200: {
            "description": "Streaming SSE response (when stream=true) "
                           "or JSON answer (when stream=false)",
        },
        404: {"description": "No relevant content found"},
    },
)
async def query(
    req:     QueryRequest,
    user_id: UserIdDep,
):
    """
    Retrieves the most relevant chunks for `question` from Pinecone,
    then generates a grounded answer with Gemini.

    **Streaming mode** (`stream: true`, default):
    Returns `text/event-stream`. Each event is `data: <token>\\n\\n`.
    Consume with `EventSource` (browser) or `requests` with `stream=True`.

    **Non-streaming mode** (`stream: false`):
    Returns a JSON object `{answer, sources}`.
    """
    log.info("Query  user=%s  doc_id=%s  stream=%s  q='%s'",
             user_id, req.doc_id, req.stream, req.question[:60])

    if req.stream:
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
            except Exception:
                log.exception("Unexpected error during streaming")
                yield "data: [ERROR] Internal server error.\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",   # disables Nginx buffering
            },
        )

    # Non-streaming path
    try:
        result = await get_rag().query(
            question=req.question,
            user_id=user_id,
            doc_id=req.doc_id,
            top_k=req.top_k,
        )
    except RAGError as exc:
        raise _rag_error_to_http(exc) from exc
    except Exception as exc:
        log.exception("Unexpected error during query")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during query. Please try again.",
        ) from exc

    return QueryResponse(
        answer=result.answer,
        sources=[
            {
                "doc_id":    s.doc_id,
                "filename":  s.filename,
                "score":     s.score,
                "chunk_idx": s.chunk_idx,
                "preview":   s.text[:120] + "…",
            }
            for s in result.sources
        ],
    )


@app.delete(
    "/docs/{doc_id}",
    response_model=DeleteResponse,
    summary="Delete a document",
    tags=["documents"],
)
async def delete_doc(
    doc_id:  str,
    user_id: UserIdDep,
) -> DeleteResponse:
    """Remove all vectors for a specific document from Pinecone."""
    try:
        deleted = await get_rag().delete_doc(user_id=user_id, doc_id=doc_id)
    except Exception as exc:
        log.exception("Error deleting doc_id=%s", doc_id)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error during deletion.",
        ) from exc

    if deleted == 0:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            detail=f"No vectors found for doc_id='{doc_id}' under this user.",
        )

    return DeleteResponse(
        doc_id=doc_id,
        deleted_chunks=deleted,
        message=f"Deleted {deleted} chunks for doc_id='{doc_id}'.",
    )
