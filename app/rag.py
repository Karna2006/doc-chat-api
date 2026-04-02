"""
rag.py — all RAG logic, no HTTP concerns here.
PineconeRAG is a singleton initialised once at startup via init().
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from typing import AsyncIterator, Optional

import fitz  # PyMuPDF
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config (read from env, all required except optionals noted)
# ---------------------------------------------------------------------------

PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]
GEMINI_API_KEY   = os.environ["GEMINI_API_KEY"]
INDEX_NAME       = os.getenv("PINECONE_INDEX",  "dochat-prod")
EMBED_MODEL      = os.getenv("EMBED_MODEL",     "all-MiniLM-L6-v2")
EMBED_DIM        = int(os.getenv("EMBED_DIM",   "384"))
CHUNK_SIZE       = int(os.getenv("CHUNK_SIZE",  "300"))
CHUNK_OVERLAP    = int(os.getenv("CHUNK_OVERLAP","40"))
TOP_K            = int(os.getenv("TOP_K",        "3"))
GEMINI_MODEL     = os.getenv("GEMINI_MODEL",    "gemini-1.5-flash")

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class IngestResult:
    doc_id:      str
    chunk_count: int
    filename:    str

@dataclass
class RetrievedChunk:
    text:      str
    score:     float
    doc_id:    str
    filename:  str
    chunk_idx: int

@dataclass
class QueryResult:
    answer:  str
    sources: list[RetrievedChunk] = field(default_factory=list)

# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class RAGError(Exception):
    """Base class for RAG errors."""

class EmptyDocumentError(RAGError):
    """PDF extracted no usable text (likely scanned/image PDF)."""

class DocumentNotFoundError(RAGError):
    """No chunks found for the given doc_id / user_id combination."""

# ---------------------------------------------------------------------------
# Core RAG class
# ---------------------------------------------------------------------------

class PineconeRAG:
    """
    Multi-tenant RAG:
      • One Pinecone index for the whole app.
      • One namespace per user  → hard isolation boundary.
      • Metadata filter by doc_id → per-document scoping within a user.
    """

    def __init__(self) -> None:
        log.info("Initialising PineconeRAG …")

        # Pinecone
        self._pc    = Pinecone(api_key=PINECONE_API_KEY)
        self._ensure_index()
        self._index = self._pc.Index(INDEX_NAME)

        # Embedder  (CPU, loads once)
        self._embedder = SentenceTransformer(EMBED_MODEL)
        log.info("Embedding model '%s' loaded.", EMBED_MODEL)

        # Text splitter
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " "],
        )

        # Gemini
        genai.configure(api_key=GEMINI_API_KEY)
        self._llm = genai.GenerativeModel(GEMINI_MODEL)
        log.info("PineconeRAG ready.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def ingest(
        self,
        pdf_bytes: bytes,
        filename:  str,
        user_id:   str,
    ) -> IngestResult:
        """Ingest a PDF: extract → chunk → embed → upsert into Pinecone."""
        doc_id = str(uuid.uuid4())

        # Run CPU-heavy work in a thread so we don't block the event loop
        chunks = await asyncio.to_thread(
            self._extract_and_chunk, pdf_bytes, filename
        )
        if not chunks:
            raise EmptyDocumentError(
                f"No text extracted from '{filename}'. "
                "It may be a scanned or image-only PDF."
            )

        vectors = await asyncio.to_thread(self._embed, chunks)
        await asyncio.to_thread(
            self._upsert, chunks, vectors, doc_id, filename, user_id
        )

        log.info("Ingested doc_id=%s  chunks=%d  user=%s", doc_id, len(chunks), user_id)
        return IngestResult(doc_id=doc_id, chunk_count=len(chunks), filename=filename)

    async def query(
        self,
        question: str,
        user_id:  str,
        doc_id:   Optional[str] = None,
        top_k:    int           = TOP_K,
    ) -> QueryResult:
        """Retrieve relevant chunks and return a grounded answer."""
        hits = await asyncio.to_thread(
            self._retrieve, question, user_id, doc_id, top_k
        )
        if not hits:
            raise DocumentNotFoundError(
                "No relevant content found. "
                "Check that the document was uploaded and the doc_id is correct."
            )

        context = "\n\n---\n\n".join(h.text for h in hits)
        prompt  = _build_prompt(question, context)
        answer  = await asyncio.to_thread(
            lambda: self._llm.generate_content(prompt).text
        )
        return QueryResult(answer=answer.strip(), sources=hits)

    async def stream_query(
        self,
        question: str,
        user_id:  str,
        doc_id:   Optional[str] = None,
        top_k:    int           = TOP_K,
    ) -> AsyncIterator[str]:
        """Stream answer tokens as Server-Sent Events."""
        hits = await asyncio.to_thread(
            self._retrieve, question, user_id, doc_id, top_k
        )
        if not hits:
            yield "data: [ERROR] No relevant content found in this document.\n\n"
            return

        context = "\n\n---\n\n".join(h.text for h in hits)
        prompt  = _build_prompt(question, context)

        # Gemini streaming runs synchronously; wrap in thread + queue
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        def _stream_to_queue() -> None:
            try:
                for chunk in self._llm.generate_content(prompt, stream=True):
                    if chunk.text:
                        queue.put_nowait(chunk.text)
            finally:
                queue.put_nowait(None)  # sentinel

        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, _stream_to_queue)

        while True:
            token = await queue.get()
            if token is None:
                break
            # SSE format expected by EventSource / Vercel AI SDK
            yield f"data: {token}\n\n"

    def health(self) -> dict:
        """Return index stats for the /health endpoint."""
        stats = self._index.describe_index_stats()
        return {
            "index":         INDEX_NAME,
            "total_vectors": stats.total_vector_count,
            "namespaces":    len(stats.namespaces),
            "embed_model":   EMBED_MODEL,
            "llm_model":     GEMINI_MODEL,
        }

    async def delete_doc(self, user_id: str, doc_id: str) -> int:
        """Delete all vectors for a specific document."""
        deleted = await asyncio.to_thread(self._delete_doc, user_id, doc_id)
        log.info("Deleted %d vectors  doc_id=%s  user=%s", deleted, doc_id, user_id)
        return deleted

    # ------------------------------------------------------------------
    # Private helpers (all sync — called via asyncio.to_thread)
    # ------------------------------------------------------------------

    def _ensure_index(self) -> None:
        existing = [i.name for i in self._pc.list_indexes()]
        if INDEX_NAME not in existing:
            log.info("Creating Pinecone index '%s' …", INDEX_NAME)
            self._pc.create_index(
                name=INDEX_NAME,
                dimension=EMBED_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            log.info("Index created.")

    def _extract_and_chunk(self, pdf_bytes: bytes, filename: str) -> list[str]:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            text = "\n".join(page.get_text() for page in doc)

        if not text.strip():
            return []

        chunks = self._splitter.split_text(text)
        log.debug("'%s' → %d chunks", filename, len(chunks))
        return chunks

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.encode(texts, show_progress_bar=False).tolist()

    def _upsert(
        self,
        chunks:   list[str],
        vectors:  list[list[float]],
        doc_id:   str,
        filename: str,
        user_id:  str,
        batch:    int = 100,
    ) -> None:
        records = [
            (
                f"{doc_id}_{i}",
                vectors[i],
                {
                    "user_id":    user_id,
                    "doc_id":     doc_id,
                    "filename":   filename,
                    "chunk_text": chunks[i],
                    "chunk_idx":  i,
                    "char_count": len(chunks[i]),
                },
            )
            for i in range(len(chunks))
        ]
        for start in range(0, len(records), batch):
            self._index.upsert(
                vectors=records[start : start + batch],
                namespace=user_id,
            )

    def _retrieve(
        self,
        question: str,
        user_id:  str,
        doc_id:   Optional[str],
        top_k:    int,
    ) -> list[RetrievedChunk]:
        q_vec = self._embedder.encode([question])[0].tolist()

        meta_filter: dict = {"user_id": {"$eq": user_id}}
        if doc_id:
            meta_filter["doc_id"] = {"$eq": doc_id}

        res = self._index.query(
            vector=q_vec,
            top_k=top_k,
            namespace=user_id,
            filter=meta_filter,
            include_metadata=True,
        )
        return [
            RetrievedChunk(
                text=m.metadata["chunk_text"],
                score=round(m.score, 4),
                doc_id=m.metadata["doc_id"],
                filename=m.metadata["filename"],
                chunk_idx=m.metadata["chunk_idx"],
            )
            for m in res.matches
        ]

    def _delete_doc(self, user_id: str, doc_id: str) -> int:
        res = self._index.query(
            vector=[0.0] * EMBED_DIM,
            top_k=1000,
            namespace=user_id,
            filter={"doc_id": {"$eq": doc_id}},
            include_metadata=False,
        )
        ids = [m.id for m in res.matches]
        if ids:
            self._index.delete(ids=ids, namespace=user_id)
        return len(ids)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_prompt(question: str, context: str) -> str:
    return (
        "Answer using ONLY the context below. "
        'If the answer is not present, say "I don\'t have that information."\n\n'
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_rag_instance: Optional[PineconeRAG] = None

def get_rag() -> PineconeRAG:
    """Return the app-wide singleton. Call init_rag() first."""
    if _rag_instance is None:
        raise RuntimeError("RAG not initialised. Call init_rag() at startup.")
    return _rag_instance

def init_rag() -> PineconeRAG:
    """Create and cache the singleton. Called once from FastAPI lifespan."""
    global _rag_instance
    _rag_instance = PineconeRAG()
    return _rag_instance
