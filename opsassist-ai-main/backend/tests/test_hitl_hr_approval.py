"""Tests for Human-in-the-Loop (HITL) leave-policy exception approval."""
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import api  # noqa: E402
import db  # noqa: E402
import graph  # noqa: E402


def _mock_llm(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        model="groq/openai/gpt-oss-120b",
        _hidden_params={"cache_hit": False},
    )


def test_leave_exception_detection():
    assert graph.is_leave_exception_request(
        "Can I get a special approval exception for 5 extra annual leave days?"
    )
    assert graph.is_leave_exception_request(
        "Please approve carry forward of extra vacation leave beyond the limit"
    )
    assert not graph.is_leave_exception_request("How do I reset my corporate VPN password?")
    assert not graph.is_leave_exception_request("What is the standard annual leave policy?")


def test_hitl_chat_interrupt_email_and_single_use_decision():
    fake_user = {"id": "user-123", "email": "emp@company.com"}
    fake_pool = object()
    stored_requests = {}
    stored_messages = []

    async def fake_ensure_conv(pool, conversation_id, user_id, title="New Conversation"):
        return {"id": conversation_id, "user_id": user_id, "title": title}

    async def fake_add_message(pool, conversation_id, role, content, citations=None, workflow_trace=None):
        msg = {
            "id": str(uuid.uuid4()),
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "citations": citations or [],
            "workflow_trace": workflow_trace or [],
        }
        stored_messages.append(msg)
        return msg

    async def fake_create_hr_request(
        pool,
        request_id,
        conversation_id,
        user_id,
        employee_email,
        question,
        policy_summary,
        decision_token,
    ):
        stored_requests[request_id] = {
            "id": request_id,
            "conversation_id": conversation_id,
            "user_id": user_id,
            "employee_email": employee_email,
            "question": question,
            "policy_summary": policy_summary,
            "token": decision_token,
            "status": "pending",
            "hr_note": "",
            "created_at": "2027-01-01T00:00:00Z",
        }
        return stored_requests[request_id]

    async def fake_resolve_hr_request(pool, request_id, decision_token, new_status, hr_note=""):
        rec = stored_requests.get(request_id)
        if not rec or rec["token"] != decision_token or rec["status"] != "pending":
            return None
        rec["status"] = new_status
        rec["hr_note"] = hr_note
        return rec

    @asynccontextmanager
    async def noop_lifespan(app):
        app.state.db_pool = fake_pool
        app.state.rag_graph = graph.compile_rag_graph(MemorySaver())
        app.state.init_task = None
        yield

    orig_lifespan = api.app.router.lifespan_context
    api.app.router.lifespan_context = noop_lifespan
    api.app.dependency_overrides[api.get_current_user] = lambda: fake_user

    sent_emails = []

    def fake_send_email(**kwargs):
        sent_emails.append(kwargs)
        return {"id": "email-1"}

    try:
        with patch.object(api, "ensure_conversation", side_effect=fake_ensure_conv), \
             patch.object(api, "add_message", side_effect=fake_add_message), \
             patch.object(api, "create_hr_request", side_effect=fake_create_hr_request), \
             patch.object(api, "resolve_hr_request", side_effect=fake_resolve_hr_request), \
             patch.object(api, "send_hr_approval_email", side_effect=fake_send_email), \
             patch.object(
                 graph,
                 "search_chroma",
                 return_value=(
                     [
                         {
                             "content": "Annual leave is 20 days; carry forward max 5 days.",
                             "source": "HR-Policy.pdf",
                             "source_type": "pinecone",
                             "title": "HR-Policy.pdf",
                             "page": 2,
                             "score": 0.91,
                             "score_pct": 91.0,
                         }
                     ],
                     {"heading": "Pinecone", "text": "Retrieved 1 chunk"},
                 ),
             ), \
             patch.object(graph.litellm, "completion", return_value=_mock_llm("Standard policy allows max 5 carry-forward days [1].")):
            with TestClient(api.app) as client:
                # 1. Employee asks for leave-policy exception -> graph interrupts + email sent
                resp = client.post(
                    "/api/chat",
                    json={
                        "query": "Please approve a leave exception to carry forward 10 extra days",
                        "conversation_id": "conv-hitl-1",
                        "use_web_search": False,
                    },
                )
                assert resp.status_code == 200, resp.text
                data = resp.json()
                assert data["pending_hitl"] is not None
                assert data["pending_hitl"]["status"] == "pending"
                assert len(sent_emails) == 1
                assert sent_emails[0]["employee_email"] == "emp@company.com"

                approve_url = sent_emails[0]["approve_url"]
                query_part = approve_url.split("?", 1)[1]

                # 2. HR clicks Approve link -> 200 HTML, resumes graph, persists HR decision
                dec_resp = client.get(f"/api/hitl/decision?{query_part}")
                assert dec_resp.status_code == 200
                assert "APPROVED" in dec_resp.text
                assert any("HR Decision: Approved" in m["content"] for m in stored_messages)

                # 3. Reusing the same single-use token is rejected
                reuse_resp = client.get(f"/api/hitl/decision?{query_part}")
                assert reuse_resp.status_code == 400
    finally:
        api.app.router.lifespan_context = orig_lifespan
        api.app.dependency_overrides.clear()


def test_manual_escalate_to_hr():
    fake_user = {"id": "user-456", "email": "staff@company.com"}
    fake_pool = object()

    @asynccontextmanager
    async def noop_lifespan(app):
        app.state.db_pool = fake_pool
        app.state.rag_graph = graph.compile_rag_graph(MemorySaver())
        app.state.init_task = None
        yield

    orig_lifespan = api.app.router.lifespan_context
    api.app.router.lifespan_context = noop_lifespan
    api.app.dependency_overrides[api.get_current_user] = lambda: fake_user

    try:
        with patch.object(api, "ensure_conversation", new=AsyncMock(return_value={"id": "conv-2"})), \
             patch.object(
                 api,
                 "create_hr_request",
                 new=AsyncMock(return_value={"id": "req-2", "status": "pending", "created_at": "2027-01-01T00:00:00Z"}),
             ), \
             patch.object(api, "send_hr_approval_email", return_value={"id": "email-2"}) as mock_email:
            with TestClient(api.app) as client:
                resp = client.post(
                    "/api/hitl/escalate",
                    json={
                        "conversation_id": "conv-2",
                        "question": "Need medical leave extension",
                        "policy_summary": "Policy requires HR sign-off.",
                    },
                )
                assert resp.status_code == 200, resp.text
                body = resp.json()
                assert body["status"] == "pending"
                mock_email.assert_called_once()
    finally:
        api.app.router.lifespan_context = orig_lifespan
        api.app.dependency_overrides.clear()
