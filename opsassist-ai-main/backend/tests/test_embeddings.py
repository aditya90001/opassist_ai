import math
import sys
from pathlib import Path

import chromadb
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import ingest  # noqa: E402
import vector_db  # noqa: E402


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def test_embed_query_dimension_and_l2_normalization():
    vec = vector_db.embeddings.embed_query("What is the HR leave policy?")
    assert len(vec) == 384
    assert math.isclose(_l2_norm(vec), 1.0, rel_tol=1e-4, abs_tol=1e-4)


def test_embed_documents_batched_dimension_and_normalization():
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


def test_model_loaded_once_per_process():
    m1 = vector_db.embeddings._get_model()
    m2 = vector_db.embeddings._get_model()
    assert m1 is m2


def test_ingest_and_retrieve_with_minilm_in_temp_collection(tmp_path, monkeypatch):
    doc_file = tmp_path / "leave_policy.txt"
    doc_file.write_text(
        "Annual leave entitlement is 20 paid days per year. "
        "Password resets must be completed through the IT self-service portal.",
        encoding="utf-8",
    )

    chroma_dir = tmp_path / "chroma_test_db"
    collection_name = "test-minilm-collection"

    def temp_get_collection(collection_name: str | None = None):
        client = chromadb.PersistentClient(path=str(chroma_dir))
        return client.get_or_create_collection(
            name=collection_name or "test-minilm-collection",
            metadata={"hnsw:space": "cosine"},
        )

    monkeypatch.setattr(ingest, "get_collection", temp_get_collection)
    monkeypatch.setattr(vector_db, "get_collection", temp_get_collection)

    summary = ingest.ingest_documents(
        str(doc_file),
        collection_name=collection_name,
        batch_size=2,
    )
    assert summary["files_processed"] == 1
    assert summary["chunks_ingested"] >= 1

    hits, trace = vector_db.search_chroma(
        "How many paid annual leave days do employees get?",
        top_k=1,
        collection_name=collection_name,
    )
    assert len(hits) == 1
    assert hits[0]["source_type"] == "pinecone"
    assert hits[0]["title"] == "leave_policy.txt"
    assert hits[0]["score_pct"] > 0.0
    assert collection_name in trace["text"]
