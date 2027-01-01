import math
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import ingest  # noqa: E402
import vector_db  # noqa: E402


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _fake_gemini_post(url, params=None, json=None, timeout=None):
    reqs = (json or {}).get("requests", [])

    class FakeResp:
        status_code = 200

        @staticmethod
        def json():
            # Deterministic non-unit vector per text to verify L2 normalization
            out = []
            for idx, r in enumerate(reqs):
                text = r["content"]["parts"][0]["text"].lower()
                val = 3.0 if "leave" in text else float(idx + 1)
                vec = [val] * 384
                if "leave" in text:
                    vec[0] = 6.0
                out.append({"values": vec})
            return {"embeddings": out}

    return FakeResp()


def test_embed_query_dimension_and_l2_normalization(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setattr(vector_db.requests, "post", _fake_gemini_post)

    vec = vector_db.embeddings.embed_query("What is the HR leave policy?")
    assert len(vec) == 384
    assert math.isclose(_l2_norm(vec), 1.0, rel_tol=1e-4, abs_tol=1e-4)


def test_embed_documents_batched_dimension_and_normalization(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setattr(vector_db.requests, "post", _fake_gemini_post)

    texts = [
        "Maternity leave is up to 26 weeks.",
        "Employees must enable multi-factor authentication on all devices.",
        "Remote work requires manager approval.",
    ]
    vecs = vector_db.embeddings.embed_documents(texts, batch_size=2)
    assert len(vecs) == len(texts)
    for vec in vecs:
        assert len(vec) == 384
        assert math.isclose(_l2_norm(vec), 1.0, rel_tol=1e-4, abs_tol=1e-4)


def test_embed_documents_empty_returns_empty_list():
    assert vector_db.embeddings.embed_documents([]) == []


def test_missing_google_api_key_fails_loudly(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(vector_db, "GOOGLE_API_KEY", "")
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        vector_db.embeddings.embed_query("test")


def test_ingest_and_retrieve_with_gemini_embeddings(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setattr(vector_db.requests, "post", _fake_gemini_post)

    doc_file = tmp_path / "leave_policy.txt"
    doc_file.write_text(
        "Annual leave entitlement is 20 paid days per year. "
        "Password resets must be completed through the IT self-service portal.",
        encoding="utf-8",
    )

    stored_vectors = []

    class FakePineconeIndex:
        def upsert(self, vectors, namespace="default"):
            stored_vectors.extend(vectors)

    def fake_search_post(url, headers=None, params=None, json=None, timeout=None):
        if "generativelanguage.googleapis.com" in url:
            return _fake_gemini_post(url, json=json)
        query_vec = json["vector"]
        scored = []
        for rec in stored_vectors:
            sim = sum(a * b for a, b in zip(query_vec, rec["values"]))
            scored.append({"id": rec["id"], "score": sim, "metadata": rec["metadata"]})
        scored.sort(key=lambda x: x["score"], reverse=True)

        class FakePineconeResp:
            status_code = 200

            @staticmethod
            def raise_for_status():
                return None

            @staticmethod
            def json():
                return {"matches": scored[: json["topK"]]}

        return FakePineconeResp()

    fake_index = FakePineconeIndex()
    monkeypatch.setattr(ingest, "ensure_index_exists", lambda index_name=None: "test-index")
    monkeypatch.setattr(ingest, "get_index", lambda index_name=None: fake_index)
    monkeypatch.setattr(vector_db, "_resolve_index_host", lambda target_index: "test.pinecone.io")
    monkeypatch.setattr(vector_db.requests, "post", fake_search_post)

    summary = ingest.ingest_documents(
        str(doc_file),
        index_name="test-index",
        namespace="test-ns",
        embed_batch_size=2,
    )
    assert summary["files_processed"] == 1
    assert summary["chunks_ingested"] >= 1

    hits, trace = vector_db.search_pinecone(
        "How many paid annual leave days do employees get?",
        top_k=1,
        index_name="test-index",
        namespace="test-ns",
    )
    assert len(hits) == 1
    assert hits[0]["source_type"] == "pinecone"
    assert hits[0]["title"] == "leave_policy.txt"
    assert hits[0]["score_pct"] > 0.0
    assert "test-index" in trace["text"]
