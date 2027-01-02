"""Neon PostgreSQL connection pooling, schema management, JWT auth, and chat history CRUD."""
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
import uuid
from typing import Any, Optional

import jwt
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from config import DATABASE_URL, JWT_ALGORITHM, JWT_EXPIRE_HOURS, JWT_SECRET_KEY


def create_async_pool(database_url: Optional[str] = None) -> AsyncConnectionPool:
    """Create an unopened AsyncConnectionPool configured for Neon + AsyncPostgresSaver."""
    url = database_url or DATABASE_URL
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not configured. Set it in backend/.env or environment variables."
        )
    return AsyncConnectionPool(
        conninfo=url,
        min_size=1,
        max_size=10,
        open=False,
        timeout=20.0,
        max_lifetime=300.0,
        max_idle=120.0,
        check=AsyncConnectionPool.check_connection,
        kwargs={"autocommit": True, "prepare_threshold": 0, "connect_timeout": 15},
    )


async def init_app_tables(pool: AsyncConnectionPool) -> None:
    """Create application tables (separate from LangGraph checkpoint tables)."""
    statements = [
        """
        CREATE TABLE IF NOT EXISTS users (
            id UUID PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            title TEXT NOT NULL DEFAULT 'New Conversation',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
            ON conversations (user_id, updated_at DESC)
        """,
        """
        CREATE TABLE IF NOT EXISTS messages (
            id BIGSERIAL PRIMARY KEY,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            citations JSONB NOT NULL DEFAULT '[]'::jsonb,
            workflow_trace JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_messages_conv_created
            ON messages (conversation_id, created_at ASC, id ASC)
        """,
        """
        CREATE TABLE IF NOT EXISTS hr_requests (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            employee_email TEXT NOT NULL,
            question TEXT NOT NULL,
            policy_summary TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
            hr_note TEXT NOT NULL DEFAULT '',
            decision_token_hash TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            resolved_at TIMESTAMPTZ
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_hr_requests_conv_created
            ON hr_requests (conversation_id, created_at DESC)
        """,
    ]
    async with pool.connection() as conn:
        for stmt in statements:
            await conn.execute(stmt)


def hash_password(password: str) -> str:
    """Hash password using stdlib scrypt with a random 16-byte salt."""
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)
    return f"{salt.hex()}:{dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored scrypt hash in constant time."""
    try:
        salt_hex, dk_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
    except ValueError:
        return False
    actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)
    return hmac.compare_digest(actual, expected)


def _get_jwt_secret() -> str:
    if not JWT_SECRET_KEY:
        raise RuntimeError(
            "JWT_SECRET_KEY is not configured. Set it in backend/.env or environment variables."
        )
    return JWT_SECRET_KEY


def create_access_token(user_id: str, email: str) -> str:
    """Create a signed HS256 JWT token."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "email": email,
        "iat": now,
        "exp": now + timedelta(hours=JWT_EXPIRE_HOURS),
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    """Decode and validate a signed JWT token."""
    return jwt.decode(token, _get_jwt_secret(), algorithms=[JWT_ALGORITHM])


async def create_user(pool: AsyncConnectionPool, email: str, password: str) -> dict[str, Any]:
    """Register a new user; raises ValueError if email already exists."""
    normalized_email = email.strip().lower()
    user_id = uuid.uuid4()
    pw_hash = hash_password(password)

    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id FROM users WHERE email = %s",
                (normalized_email,),
            )
            if await cur.fetchone():
                raise ValueError("An account with this email already exists.")

            await cur.execute(
                """
                INSERT INTO users (id, email, password_hash)
                VALUES (%s, %s, %s)
                RETURNING id, email, created_at
                """,
                (user_id, normalized_email, pw_hash),
            )
            row = await cur.fetchone()
    return {
        "id": str(row["id"]),
        "email": row["email"],
        "created_at": row["created_at"].isoformat(),
    }


async def authenticate_user(
    pool: AsyncConnectionPool, email: str, password: str
) -> Optional[dict[str, Any]]:
    """Verify credentials and return user dict, or None if invalid."""
    normalized_email = email.strip().lower()
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, email, password_hash, created_at FROM users WHERE email = %s",
                (normalized_email,),
            )
            row = await cur.fetchone()
    if not row or not verify_password(password, row["password_hash"]):
        return None
    return {
        "id": str(row["id"]),
        "email": row["email"],
        "created_at": row["created_at"].isoformat(),
    }


async def get_user_by_id(pool: AsyncConnectionPool, user_id: str) -> Optional[dict[str, Any]]:
    """Fetch user by UUID string."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, email, created_at FROM users WHERE id = %s",
                (user_id,),
            )
            row = await cur.fetchone()
    if not row:
        return None
    return {
        "id": str(row["id"]),
        "email": row["email"],
        "created_at": row["created_at"].isoformat(),
    }


async def ensure_conversation(
    pool: AsyncConnectionPool,
    conversation_id: str,
    user_id: str,
    title: str = "New Conversation",
) -> dict[str, Any]:
    """Idempotently create or fetch a conversation, enforcing user ownership.

    Concurrent requests with the same conversation_id safely resolve to one row
    via ON CONFLICT DO NOTHING. Raises PermissionError if owned by another user.
    """
    clean_title = (title or "New Conversation").strip()[:80] or "New Conversation"
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                INSERT INTO conversations (id, user_id, title)
                VALUES (%s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (conversation_id, user_id, clean_title),
            )
            await cur.execute(
                "SELECT id, user_id, title, created_at, updated_at FROM conversations WHERE id = %s",
                (conversation_id,),
            )
            row = await cur.fetchone()

    if not row or str(row["user_id"]) != str(user_id):
        raise PermissionError("You do not have access to this conversation.")

    return {
        "id": row["id"],
        "user_id": str(row["user_id"]),
        "title": row["title"],
        "created_at": row["created_at"].isoformat(),
        "updated_at": row["updated_at"].isoformat(),
    }


async def list_user_conversations(
    pool: AsyncConnectionPool, user_id: str
) -> list[dict[str, Any]]:
    """List all conversations belonging to a user, newest first."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT id, title, created_at, updated_at
                FROM conversations
                WHERE user_id = %s
                ORDER BY updated_at DESC
                """,
                (user_id,),
            )
            rows = await cur.fetchall()
    return [
        {
            "id": r["id"],
            "title": r["title"],
            "created_at": r["created_at"].isoformat(),
            "updated_at": r["updated_at"].isoformat(),
        }
        for r in rows
    ]


async def get_conversation_messages(
    pool: AsyncConnectionPool,
    conversation_id: str,
    user_id: str,
) -> list[dict[str, Any]]:
    """Fetch ordered messages for a conversation after verifying ownership."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT user_id FROM conversations WHERE id = %s",
                (conversation_id,),
            )
            conv = await cur.fetchone()
            if not conv:
                raise LookupError("Conversation not found.")
            if str(conv["user_id"]) != str(user_id):
                raise PermissionError("You do not have access to this conversation.")

            await cur.execute(
                """
                SELECT id, role, content, citations, workflow_trace, created_at
                FROM messages
                WHERE conversation_id = %s
                ORDER BY created_at ASC, id ASC
                """,
                (conversation_id,),
            )
            rows = await cur.fetchall()

    return [
        {
            "id": r["id"],
            "role": r["role"],
            "content": r["content"],
            "citations": r["citations"] or [],
            "workflow_trace": r["workflow_trace"] or [],
            "created_at": r["created_at"].isoformat(),
        }
        for r in rows
    ]


async def add_message(
    pool: AsyncConnectionPool,
    conversation_id: str,
    role: str,
    content: str,
    citations: Optional[list[dict[str, Any]]] = None,
    workflow_trace: Optional[list[dict[str, str]]] = None,
) -> None:
    """Persist a user or assistant message and update conversation timestamp."""
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO messages (conversation_id, role, content, citations, workflow_trace)
            VALUES (%s, %s, %s, %s::jsonb, %s::jsonb)
            """,
            (
                conversation_id,
                role,
                content,
                json.dumps(citations or []),
                json.dumps(workflow_trace or []),
            ),
        )
        await conn.execute(
            "UPDATE conversations SET updated_at = NOW() WHERE id = %s",
            (conversation_id,),
        )


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


async def create_hr_request(
    pool: AsyncConnectionPool,
    request_id: str,
    conversation_id: str,
    user_id: str,
    employee_email: str,
    question: str,
    policy_summary: str,
    decision_token: str,
) -> dict[str, Any]:
    """Persist a pending HR HITL approval request."""
    token_hash = _hash_token(decision_token)
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                INSERT INTO hr_requests (
                    id, conversation_id, user_id, employee_email,
                    question, policy_summary, status, decision_token_hash
                )
                VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s)
                RETURNING id, conversation_id, status, created_at
                """,
                (
                    request_id,
                    conversation_id,
                    user_id,
                    employee_email,
                    question,
                    policy_summary,
                    token_hash,
                ),
            )
            row = await cur.fetchone()
    return {
        "id": row["id"],
        "conversation_id": row["conversation_id"],
        "status": row["status"],
        "created_at": row["created_at"].isoformat(),
    }


async def resolve_hr_request(
    pool: AsyncConnectionPool,
    request_id: str,
    decision_token: str,
    new_status: str,
    hr_note: str = "",
) -> Optional[dict[str, Any]]:
    """Atomically resolve a pending HR request if the single-use token matches."""
    if new_status not in ("approved", "rejected"):
        raise ValueError("Invalid HR decision status.")
    token_hash = _hash_token(decision_token)
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                UPDATE hr_requests
                SET status = %s,
                    hr_note = %s,
                    resolved_at = NOW()
                WHERE id = %s
                  AND decision_token_hash = %s
                  AND status = 'pending'
                RETURNING id, conversation_id, user_id, employee_email, question, policy_summary, status, resolved_at
                """,
                (new_status, hr_note, request_id, token_hash),
            )
            row = await cur.fetchone()
    if not row:
        return None
    return {
        "id": row["id"],
        "conversation_id": row["conversation_id"],
        "user_id": str(row["user_id"]),
        "employee_email": row["employee_email"],
        "question": row["question"],
        "policy_summary": row["policy_summary"],
        "status": row["status"],
        "resolved_at": row["resolved_at"].isoformat() if row["resolved_at"] else None,
    }


async def get_latest_hr_request(
    pool: AsyncConnectionPool,
    conversation_id: str,
    user_id: str,
) -> Optional[dict[str, Any]]:
    """Fetch the latest HR approval request for a conversation owned by user_id."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT id, status, question, hr_note, created_at, resolved_at
                FROM hr_requests
                WHERE conversation_id = %s AND user_id = %s
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (conversation_id, user_id),
            )
            row = await cur.fetchone()
    if not row:
        return None
    return {
        "id": row["id"],
        "status": row["status"],
        "question": row["question"],
        "hr_note": row["hr_note"],
        "created_at": row["created_at"].isoformat(),
        "resolved_at": row["resolved_at"].isoformat() if row["resolved_at"] else None,
    }
