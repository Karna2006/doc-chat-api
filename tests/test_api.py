"""
tests/test_api.py — integration smoke tests.
Run with:  pytest tests/ -v
Requires the server to be running on localhost:8000.
"""

import io
import time

import pytest
import requests

BASE    = "http://localhost:8000"
HEADERS = {"X-User-Id": "test_user_pytest"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_minimal_pdf() -> bytes:
    """Return a tiny but valid PDF with one line of text using PyMuPDF."""
    import fitz
    doc  = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "This is a test document about refund policies.")
    page.insert_text((72, 92), "Our refund policy allows returns within 30 days.")
    page.insert_text((72, 112), "Contact support@example.com for assistance.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHealth:
    def test_returns_200(self):
        r = requests.get(f"{BASE}/health")
        assert r.status_code == 200

    def test_response_shape(self):
        data = requests.get(f"{BASE}/health").json()
        assert data["status"] == "ok"
        assert "total_vectors" in data
        assert "embed_model" in data
        assert "uptime_s" in data


class TestUpload:
    def test_valid_pdf_returns_201(self):
        pdf = _make_minimal_pdf()
        r = requests.post(
            f"{BASE}/upload",
            headers=HEADERS,
            files={"file": ("test.pdf", pdf, "application/pdf")},
        )
        assert r.status_code == 201
        data = r.json()
        assert "doc_id" in data
        assert data["chunk_count"] >= 1
        assert data["filename"] == "test.pdf"

    def test_non_pdf_rejected(self):
        r = requests.post(
            f"{BASE}/upload",
            headers=HEADERS,
            files={"file": ("test.txt", b"hello", "text/plain")},
        )
        assert r.status_code == 400

    def test_empty_file_rejected(self):
        r = requests.post(
            f"{BASE}/upload",
            headers=HEADERS,
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert r.status_code == 400

    def test_returns_doc_id_for_delete(self):
        pdf  = _make_minimal_pdf()
        data = requests.post(
            f"{BASE}/upload",
            headers=HEADERS,
            files={"file": ("del_test.pdf", pdf, "application/pdf")},
        ).json()
        assert len(data["doc_id"]) == 36  # UUID4 format


class TestQuery:
    @pytest.fixture(scope="class")
    def doc_id(self):
        """Upload once, reuse doc_id across query tests."""
        pdf  = _make_minimal_pdf()
        data = requests.post(
            f"{BASE}/upload",
            headers=HEADERS,
            files={"file": ("query_test.pdf", pdf, "application/pdf")},
        ).json()
        time.sleep(1)  # give Pinecone a moment to index
        return data["doc_id"]

    def test_non_streaming_returns_answer(self, doc_id):
        r = requests.post(
            f"{BASE}/query",
            headers=HEADERS,
            json={"question": "What is the refund policy?",
                  "doc_id": doc_id, "stream": False},
        )
        assert r.status_code == 200
        data = r.json()
        assert "answer" in data
        assert len(data["answer"]) > 0
        assert "sources" in data
        assert len(data["sources"]) >= 1

    def test_streaming_returns_sse(self, doc_id):
        r = requests.post(
            f"{BASE}/query",
            headers=HEADERS,
            json={"question": "What is the refund policy?",
                  "doc_id": doc_id, "stream": True},
            stream=True,
        )
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]

        tokens = []
        for line in r.iter_lines():
            if line and line.startswith(b"data: "):
                tokens.append(line[6:].decode())
        assert len(tokens) > 0

    def test_wrong_doc_id_returns_404(self):
        r = requests.post(
            f"{BASE}/query",
            headers=HEADERS,
            json={"question": "Anything",
                  "doc_id": "00000000-0000-0000-0000-000000000000",
                  "stream": False},
        )
        assert r.status_code == 404

    def test_cross_user_isolation(self, doc_id):
        """User B cannot retrieve User A's document."""
        r = requests.post(
            f"{BASE}/query",
            headers={"X-User-Id": "user_b_should_not_see_this"},
            json={"question": "refund", "doc_id": doc_id, "stream": False},
        )
        assert r.status_code == 404


class TestDelete:
    def test_delete_doc(self):
        pdf    = _make_minimal_pdf()
        data   = requests.post(
            f"{BASE}/upload",
            headers=HEADERS,
            files={"file": ("to_delete.pdf", pdf, "application/pdf")},
        ).json()
        doc_id = data["doc_id"]

        r = requests.delete(
            f"{BASE}/docs/{doc_id}",
            headers=HEADERS,
        )
        assert r.status_code == 200
        assert r.json()["deleted_chunks"] >= 1

    def test_delete_nonexistent_returns_404(self):
        r = requests.delete(
            f"{BASE}/docs/does-not-exist",
            headers=HEADERS,
        )
        assert r.status_code == 404
