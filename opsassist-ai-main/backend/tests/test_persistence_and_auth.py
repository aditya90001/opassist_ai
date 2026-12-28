"""Tests for Neon PostgreSQL AsyncPostgresSaver persistence, auth, and user isolation."""
import asyncio
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import api  # noqa: E402
import config  # noqa: E402
import db  # noqa: E402
import graph  # noqa: E402


def _mock_llm(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        model="groq/openai/gpt-oss-120b",
        _hidden_params={"cache_hit": False},
    )


async def _run_neon_persistence_test():
    if not config.DATABASE_URL or not config.JWT_SECRET_KEY:
        pytest.skip("DATABASE_URL and JWT_SECRET_KEY must be set in backend/.env")

    suffix = uuid.uuid4().hex[:8]
    email_a = f"user_a_{suffix}@company.com"
    email_b = f"user_b_{suffix}@company.com"
    conv_a1 = f"conv-a1-{suffix}"
    conv_a2 = f"conv-a2-{suffix}"

    # --- Lifecycle 1: First server instance ---
    pool1 = db.create_async_pool()
    await pool1.open()
    try:
        cp1 = AsyncPostgresSaver(pool1)
        await cp1.setup()
        await db.init_app_tables(pool1)

        user_a = await db.create_user(pool1, email_a, "secret123")
        user_b = await db.create_user(pool1, email_b, "secret123")

        token_a = db.create_access_token(user_a["id"], user_a["email"])
        token_b = db.create_access_token(user_b["id"], user_b["email"])
        assert db.decode_access_token(token_a)["sub"] == user_a["id"]

        await db.ensure_conversation(pool1, conv_a1, user_a["id"], title="VPN Issue")
        await db.ensure_conversation(pool1, conv_a2, user_a["id"], title="Leave Policy")

        rag1 = graph.compile_rag_graph(cp1)
        with patch.object(graph, "search_chroma", return_value=([], {"heading": "Pinecone", "text": "0"})), \
             patch.object(graph.litellm, "completion", return_value=_mock_llm("Turn 1 answer")):
            res1 = await rag1.ainvoke(
                {
                    "query": "My VPN is down",
                    "use_web_search": False,
                    "tavily_max_results": 3,
                    "pinecone_docs": [],
                    "tavily_docs": [],
                    "answer": "",
                    "citations": [],
                    "workflow_trace": [],
                },
                config={"configurable": {"thread_id": conv_a1}},
            )
        await db.add_message(pool1, conv_a1, "user", "My VPN is down")
        await db.add_message(pool1, conv_a1, "assistant", res1["answer"])
    finally:
        await pool1.close()

    # --- Lifecycle 2: Simulated server restart / second Uvicorn worker ---
    pool2 = db.create_async_pool()
    await pool2.open()
    try:
        cp2 = AsyncPostgresSaver(pool2)
        rag2 = graph.compile_rag_graph(cp2)

        # 1. LangGraph checkpoint persisted across restart
        saved_state = await rag2.aget_state({"configurable": {"thread_id": conv_a1}})
        assert saved_state.values["answer"] == "Turn 1 answer"
        assert len(saved_state.values["messages"]) == 2

        # 2. Resume same conversation using original thread_id
        with patch.object(graph, "search_chroma", return_value=([], {"heading": "Pinecone", "text": "0"})), \
             patch.object(graph.litellm, "completion", return_value=_mock_llm("Turn 2 answer")):
            res2 = await rag2.ainvoke(
                {
                    "query": "Still not connecting",
                    "use_web_search": False,
                    "tavily_max_results": 3,
                    "pinecone_docs": [],
                    "tavily_docs": [],
                    "answer": "",
                    "citations": [],
                    "workflow_trace": [],
                },
                config={"configurable": {"thread_id": conv_a1}},
            )
        await db.add_message(pool2, conv_a1, "user", "Still not connecting")
        await db.add_message(pool2, conv_a1, "assistant", res2["answer"])

        # 3. Messages remain ordered across restarts
        msgs_a1 = await db.get_conversation_messages(pool2, conv_a1, user_a["id"])
        assert [m["content"] for m in msgs_a1] == [
            "My VPN is down",
            "Turn 1 answer",
            "Still not connecting",
            "Turn 2 answer",
        ]

        # 4. Multiple conversations for one user remain separate
        convs_a = await db.list_user_conversations(pool2, user_a["id"])
        conv_ids_a = {c["id"] for c in convs_a}
        assert {conv_a1, conv_a2}.issubset(conv_ids_a)
        msgs_a2 = await db.get_conversation_messages(pool2, conv_a2, user_a["id"])
        assert msgs_a2 == []

        # 5. User B cannot access User A's conversation
        with pytest.raises(PermissionError):
            await db.get_conversation_messages(pool2, conv_a1, user_b["id"])
        with pytest.raises(PermissionError):
            await db.ensure_conversation(pool2, conv_a1, user_b["id"], title="Hijack")
        assert await db.list_user_conversations(pool2, user_b["id"]) == []

        # Cleanup test rows
        async with pool2.connection() as conn:
            await conn.execute("DELETE FROM users WHERE id IN (%s, %s)", (user_a["id"], user_b["id"]))
    finally:
        await pool2.close()


def test_neon_persistence_across_restart_and_user_isolation():
    if sys.platform == "win32":
        asyncio.run(_run_neon_persistence_test(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(_run_neon_persistence_test())


def test_database_failure_handled_gracefully():
    api.app.dependency_overrides[api.get_current_user] = lambda: {
        "id": "00000000-0000-0000-0000-000000000001",
        "email": "test@company.com",
    }
    api.app.state.db_pool = object()
    client = TestClient(api.app)

    with patch.object(api, "list_user_conversations", new=AsyncMock(side_effect=RuntimeError("db down"))):
        res = client.get("/api/conversations", headers={"Authorization": "Bearer fake"})

    assert res.status_code == 503
    assert "failed to load conversations" in res.json()["detail"].lower()
    assert "postgresql://" not in res.json()["detail"].lower()
