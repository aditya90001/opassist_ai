import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import ingest  # noqa: E402
import vector_db  # noqa: E402


def _fake_vec(val: float = 0.01, dim: int = 384) -> list[float]:
    return [val] * dim


def _mock_pinecone_rest(monkeypatch, payload_or_exc):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        if isinstance(payload_or_exc, Exception):
            raise payload_or_exc

        class FakeResp:
            status_code = 200

            @staticmethod
            def raise_for_status():
                return None

            @staticmethod
            def json():
                return payload_or_exc

        return FakeResp()

    monkeypatch.setattr(vector_db, "_resolve_index_host", lambda target_index: "test.pinecone.io")
    monkeypatch.setattr(vector_db.requests, "post", fake_post)
    return captured


def test_search_pinecone_returns_formatted_hits_and_trace(monkeypatch):
    captured = _mock_pinecone_rest(
        monkeypatch,
        {
            "matches": [
                {
                    "id": "chunk-1",
                    "score": 0.9123,
                    "metadata": {
                        "source": "HR-Policy.pdf",
                        "page": 4,
                        "text": "Annual leave is 20 days per year.",
                        "document_type": "pdf",
                        "category": "hr",
                        "chunk_id": "chunk-1",
                    },
                }
            ]
        },
    )
    monkeypatch.setattr(vector_db.embeddings, "embed_query", lambda q: _fake_vec())

    hits, trace = vector_db.search_pinecone(
        "What is annual leave?",
        top_k=3,
        namespace="test-ns",
        metadata_filter={"category": {"$eq": "hr"}},
    )

    assert len(hits) == 1
    assert hits[0]["source_type"] == "pinecone"
    assert hits[0]["title"] == "HR-Policy.pdf"
    assert hits[0]["page"] == 4
    assert hits[0]["content"] == "Annual leave is 20 days per year."
    assert hits[0]["score_pct"] == 91.2
    assert hits[0]["category"] == "hr"
    assert hits[0]["document_type"] == "pdf"
    assert hits[0]["chunk_id"] == "chunk-1"
    assert "Pinecone Vector Retrieval" == trace["heading"]
    assert "test-ns" in trace["text"]

    assert captured["url"] == "https://test.pinecone.io/query"
    assert captured["json"]["namespace"] == "test-ns"
    assert captured["json"]["filter"] == {"category": {"$eq": "hr"}}
    assert captured["json"]["includeMetadata"] is True


def test_search_pinecone_empty_results(monkeypatch):
    _mock_pinecone_rest(monkeypatch, {"matches": []})
    monkeypatch.setattr(vector_db.embeddings, "embed_query", lambda q: _fake_vec())

    hits, trace = vector_db.search_pinecone("unknown topic", top_k=3)
    assert hits == []
    assert "Found 0 chunks" in trace["text"]


def test_search_pinecone_handles_missing_metadata(monkeypatch):
    _mock_pinecone_rest(
        monkeypatch,
        {"matches": [{"id": "m-1", "score": 0.5, "metadata": None}]},
    )
    monkeypatch.setattr(vector_db.embeddings, "embed_query", lambda q: _fake_vec())

    hits, _ = vector_db.search_pinecone("query", top_k=1)
    assert len(hits) == 1
    assert hits[0]["title"] == "Internal Document"
    assert hits[0]["page"] == "N/A"
    assert hits[0]["content"] == ""
    assert hits[0]["chunk_id"] == "m-1"


def test_search_pinecone_invalid_dimension_raises(monkeypatch):
    monkeypatch.setattr(vector_db.embeddings, "embed_query", lambda q: [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="dimension mismatch"):
        vector_db.search_pinecone("bad dim query", top_k=2)


def test_search_pinecone_api_error_returns_empty_and_trace(monkeypatch):
    _mock_pinecone_rest(monkeypatch, RuntimeError("Pinecone unreachable"))
    monkeypatch.setattr(vector_db.embeddings, "embed_query", lambda q: _fake_vec())

    hits, trace = vector_db.search_pinecone("query", top_k=2)
    assert hits == []
    assert "Retrieval failed" in trace["text"]
    assert "RuntimeError" in trace["text"]


def test_ingest_batches_upserts_and_sets_metadata(tmp_path, monkeypatch):
    doc = tmp_path / "security_policy.txt"
    doc.write_text("MFA is mandatory. " * 120, encoding="utf-8")

    mock_index = MagicMock()
    mock_ensure = MagicMock(return_value="test-index")
    monkeypatch.setattr(ingest, "ensure_index_exists", mock_ensure)
    monkeypatch.setattr(ingest, "get_index", lambda index_name=None: mock_index)
    monkeypatch.setattr(
        ingest.embeddings,
        "embed_documents",
        lambda texts, batch_size=32: [_fake_vec() for _ in texts],
    )

    summary = ingest.ingest_documents(
        str(doc),
        index_name="test-index",
        namespace="ns-1",
        category="it_security",
        upsert_batch_size=2,
    )

    assert summary["files_processed"] == 1
    assert summary["chunks_ingested"] >= 2
    assert summary["index"] == "test-index"
    assert summary["namespace"] == "ns-1"
    mock_ensure.assert_called_once_with(index_name="test-index")
    assert mock_index.upsert.call_count >= 1

    first_batch = mock_index.upsert.call_args_list[0].kwargs["vectors"]
    sample_meta = first_batch[0]["metadata"]
    assert sample_meta["source"] == "security_policy.txt"
    assert sample_meta["document_type"] == "txt"
    assert sample_meta["category"] == "it_security"
    assert "chunk_id" in sample_meta
    assert "text" in sample_meta


def test_delete_document_vectors_uses_source_filter(monkeypatch):
    mock_index = MagicMock()
    monkeypatch.setattr(vector_db, "get_index", lambda index_name=None: mock_index)

    vector_db.delete_document_vectors("HR-Policy.pdf", namespace="ns-hr")
    mock_index.delete.assert_called_once_with(
        filter={"source": {"$eq": "HR-Policy.pdf"}},
        namespace="ns-hr",
    )


@pytest.mark.skipif(
    os.getenv("RUN_PINECONE_INTEGRATION") != "1" or not os.getenv("PINECONE_API_KEY"),
    reason="Set RUN_PINECONE_INTEGRATION=1 and PINECONE_API_KEY to run live Pinecone test.",
)
def test_live_pinecone_roundtrip():
    vector_db.ensure_index_exists()
    hits, trace = vector_db.search_pinecone("What is the leave policy?", top_k=2)
    assert isinstance(hits, list)
    assert "heading" in trace
