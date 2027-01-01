import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import litellm
import pytest
from fastapi.testclient import TestClient

# Ensure backend/ is on sys.path so relative imports in api.py/graph.py resolve
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import api  # noqa: E402
import graph  # noqa: E402
import vector_db  # noqa: E402


@pytest.fixture(autouse=True)
def _setup_test_app_state():
    api.app.state.db_pool = MagicMock()
    api.app.state.rag_graph = graph.compile_rag_graph()
    api.app.dependency_overrides[api.get_current_user] = lambda: {
        "id": "00000000-0000-0000-0000-000000000001",
        "email": "test@company.com",
    }
    yield


client = TestClient(api.app)


def _mock_litellm_response(text: str = "Mocked grounded answer [1].", model: str = "openai/gpt-oss-120b"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        model=model,
        _hidden_params={"cache_hit": False},
    )


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_chat_internal_kb_with_web_search_disabled():
    kb_docs = [
        {
            "source_type": "pinecone",
            "title": "HR-Policy.pdf",
            "page": 7,
            "content": "Maternity leave is up to 26 weeks.",
            "score_pct": 88.5,
        }
    ]
    kb_trace = {"heading": "Pinecone Vector Retrieval", "text": "Found 1 chunks from index 'opsassist-rag-index'"}

    with patch.object(api, "ensure_conversation", new=AsyncMock(return_value={"id": "t-kb-only"})), \
         patch.object(api, "add_message", new=AsyncMock()), \
         patch.object(graph, "search_chroma", return_value=(kb_docs, kb_trace)), \
         patch.object(graph.litellm, "completion", return_value=_mock_litellm_response()):
        res = client.post(
            "/api/chat",
            json={"query": "What is maternity leave?", "thread_id": "t-kb-only", "use_web_search": False},
        )

    assert res.status_code == 200
    data = res.json()
    assert data["thread_id"] == "t-kb-only"
    assert "Mocked grounded answer" in data["answer"]
    assert len(data["citations"]) == 1
    assert data["citations"][0]["type"] == "pinecone"
    assert data["citations"][0]["ref"] == "page 7"
    assert any("Tavily Web Search" in t["heading"] and "Skipped" in t["text"] for t in data["workflow_trace"])


def test_chat_optional_web_search_routing_and_citations():
    kb_docs = [
        {
            "source_type": "pinecone",
            "title": "HR-Policy.pdf",
            "page": 2,
            "content": "Internal policy text.",
            "score_pct": 75.0,
        }
    ]
    kb_trace = {"heading": "Pinecone Vector Retrieval", "text": "Found 1 chunks"}
    web_docs = [
        {
            "source_type": "tavily",
            "title": "External Update",
            "url": "https://example.com/update",
            "content": "External web text.",
            "score_pct": 91.0,
        }
    ]
    web_trace = {"heading": "Tavily Web Search", "text": "Found 1 live results"}

    with patch.object(api, "ensure_conversation", new=AsyncMock(return_value={"id": "t-web"})), \
         patch.object(api, "add_message", new=AsyncMock()), \
         patch.object(graph, "TAVILY_API_KEY", "tvly-test-key"), \
         patch.object(graph, "search_chroma", return_value=(kb_docs, kb_trace)), \
         patch.object(graph, "search_tavily", return_value=(web_docs, web_trace)), \
         patch.object(graph.litellm, "completion", return_value=_mock_litellm_response("Answer [1][2].")):
        res = client.post(
            "/api/chat",
            json={"query": "Policy and latest update?", "thread_id": "t-web", "use_web_search": True},
        )

    assert res.status_code == 200
    data = res.json()
    assert len(data["citations"]) == 2
    assert data["citations"][0]["type"] == "pinecone"
    assert data["citations"][1]["type"] == "tavily"
    assert data["citations"][1]["ref"] == "https://example.com/update"


def test_chat_pii_masking_before_retrieval():
    captured_queries = []

    def fake_search_chroma(query, top_k=4):
        captured_queries.append(query)
        return [], {"heading": "Pinecone Vector Retrieval", "text": "Found 0 chunks"}

    with patch.object(api, "ensure_conversation", new=AsyncMock(return_value={"id": "t-pii"})), \
         patch.object(api, "add_message", new=AsyncMock()), \
         patch.object(graph, "search_chroma", side_effect=fake_search_chroma), \
         patch.object(graph.litellm, "completion", return_value=_mock_litellm_response("No docs.")):
        res = client.post(
            "/api/chat",
            json={"query": "Email me at alice@example.com about leave", "thread_id": "t-pii", "use_web_search": False},
        )

    assert res.status_code == 200
    assert len(captured_queries) == 1
    assert "alice@example.com" not in captured_queries[0]
    assert any("pii_detected: true" in t["text"] for t in res.json()["workflow_trace"])


def test_chat_thread_isolation():
    with patch.object(api, "ensure_conversation", new=AsyncMock(return_value={"id": "thread-A"})), \
         patch.object(api, "add_message", new=AsyncMock()), \
         patch.object(graph, "search_chroma", return_value=([], {"heading": "Pinecone Vector Retrieval", "text": "0"})), \
         patch.object(graph.litellm, "completion", side_effect=[
             _mock_litellm_response("Answer for thread A"),
             _mock_litellm_response("Answer for thread B"),
         ]):
        res_a = client.post("/api/chat", json={"query": "Q1", "thread_id": "thread-A", "use_web_search": False})
        res_b = client.post("/api/chat", json={"query": "Q2", "thread_id": "thread-B", "use_web_search": False})

    assert res_a.status_code == 200 and res_b.status_code == 200
    assert res_a.json()["thread_id"] == "thread-A"
    assert res_b.json()["thread_id"] == "thread-B"
    assert res_a.json()["answer"] == "Answer for thread A"
    assert res_b.json()["answer"] == "Answer for thread B"


def test_upload_disabled_for_end_users():
    res = client.post(
        "/api/upload",
        files={"file": ("sample_test.txt", b"IT support policy content.", "text/plain")},
    )

    assert res.status_code == 403
    assert "disabled" in res.json()["detail"].lower()
    assert not (api.UPLOAD_DIR / "sample_test.txt").exists()


def test_empty_pinecone_collection(monkeypatch):
    class EmptyResp:
        status_code = 200

        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {"matches": []}

    monkeypatch.setattr(vector_db, "_resolve_index_host", lambda target_index: "test.pinecone.io")
    monkeypatch.setattr(vector_db.requests, "post", lambda *args, **kwargs: EmptyResp())
    monkeypatch.setattr(vector_db.embeddings, "embed_query", lambda q: [0.01] * 384)

    hits, trace = vector_db.search_chroma("any query", top_k=4)

    assert hits == []
    assert "0 chunks" in trace["text"].lower()


def test_missing_api_key_error_handling():
    with patch.object(api, "ensure_conversation", new=AsyncMock(return_value={"id": "t-auth-err"})), \
         patch.object(api, "add_message", new=AsyncMock()), \
         patch.object(graph, "search_chroma", return_value=([], {"heading": "Pinecone Vector Retrieval", "text": "0"})), \
         patch.object(graph.litellm, "completion", side_effect=litellm.AuthenticationError(
             message="Invalid API key", llm_provider="groq", model="openai/gpt-oss-120b"
         )):
        res = client.post(
            "/api/chat",
            json={"query": "Test missing key", "thread_id": "t-auth-err", "use_web_search": False},
        )

    assert res.status_code == 200
    data = res.json()
    assert "Unable to generate a response right now" in data["answer"]
    assert any("AuthenticationError" in t["text"] for t in data["workflow_trace"])
