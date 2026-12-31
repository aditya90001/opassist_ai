import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import uuid

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import jwt
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from config import PINECONE_API_KEY
from db import (
    add_message,
    authenticate_user,
    create_access_token,
    create_async_pool,
    create_user,
    decode_access_token,
    ensure_conversation,
    get_conversation_messages,
    get_user_by_id,
    init_app_tables,
    list_user_conversations,
)
from graph import compile_rag_graph
from guardrails import validate_query
from ingest import ingest_documents
from intent_router import route_intent
from vector_db import get_namespace_vector_count

limiter = Limiter(key_func=get_remote_address)

# Folder containing company-approved source documents
UPLOAD_DIR = Path(__file__).parent / "data"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _seed_pinecone_sync() -> None:
    if not PINECONE_API_KEY:
        print("[startup] PINECONE_API_KEY not set; skipping auto-ingest.")
        return
    try:
        if get_namespace_vector_count() == 0 and any(UPLOAD_DIR.iterdir()):
            ingest_documents(str(UPLOAD_DIR))
    except Exception as exc:
        print(f"[startup] Auto-ingest skipped: {exc}")


async def _init_db_and_seed(app: FastAPI) -> None:
    """Open Neon pool, run checkpointer/table setup, and seed Pinecone."""
    print("[startup] Opening Neon PostgreSQL connection pool...", flush=True)
    pool = create_async_pool()
    await pool.open(wait=True, timeout=20.0)
    print("[startup] Running AsyncPostgresSaver.setup()...", flush=True)
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    print("[startup] Initializing application tables...", flush=True)
    await init_app_tables(pool)

    app.state.db_pool = pool
    app.state.checkpointer = checkpointer
    app.state.rag_graph = compile_rag_graph(checkpointer)
    print("[startup] Database and LangGraph ready.", flush=True)

    # Run Pinecone check/seeding separately so auth & chat endpoints don't block on it
    app.state.seed_task = asyncio.create_task(asyncio.to_thread(_seed_pinecone_sync))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Bind port immediately, initialize Neon pool & AsyncPostgresSaver, and close cleanly."""
    app.state.db_pool = None
    app.state.rag_graph = None
    app.state.seed_task = None
    init_task = asyncio.create_task(_init_db_and_seed(app))
    app.state.init_task = init_task
    try:
        yield
    finally:
        if not init_task.done():
            init_task.cancel()
        seed_task = getattr(app.state, "seed_task", None)
        if seed_task is not None and not seed_task.done():
            seed_task.cancel()
        pool = getattr(app.state, "db_pool", None)
        if pool is not None:
            await pool.close()


app = FastAPI(title="RAG Backend API", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://frontend-one-chi-82.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AuthRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=128)


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Dict[str, Any]


class ConversationCreateRequest(BaseModel):
    title: Optional[str] = "New Conversation"


class ChatRequest(BaseModel):
    query: str
    conversation_id: Optional[str] = None
    thread_id: str = "session-1"
    use_web_search: bool = True
    tavily_max_results: int = Field(default=3, ge=1, le=10)
    top_k: Optional[int] = Field(default=None, ge=1, le=10)
    pinecone_top_k: int = Field(default=3, ge=1, le=10)


class ChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    workflow_trace: List[Dict[str, str]]
    thread_id: str
    conversation_id: str


async def _ensure_initialized(request: Request):
    init_task = getattr(request.app.state, "init_task", None)
    if init_task is not None and not init_task.done():
        try:
            await init_task
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Service initialization failed ({type(exc).__name__}).",
            )


async def _get_pool(request: Request):
    await _ensure_initialized(request)
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None:
        raise HTTPException(
            status_code=503,
            detail="Database connection pool is not initialized.",
        )
    return pool


async def get_current_user(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required.")

    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = decode_access_token(token)
        user_id = payload.get("sub")
        if not user_id:
            raise HTTPException(status_code=401, detail="Invalid authentication token.")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired authentication token.")

    pool = await _get_pool(request)
    try:
        user = await get_user_by_id(pool, user_id)
    except Exception:
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")

    if not user:
        raise HTTPException(status_code=401, detail="User account not found.")
    return user


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models")
def list_models():
    return {"status": "ok"}


@app.post("/api/auth/register", response_model=AuthResponse)
@limiter.limit("10/minute")
async def register(request: Request, body: AuthRequest):
    pool = await _get_pool(request)
    try:
        user = await create_user(pool, body.email, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        print(f"[auth/register] DB error: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")

    token = create_access_token(user["id"], user["email"])
    return AuthResponse(access_token=token, user=user)


@app.post("/api/auth/login", response_model=AuthResponse)
@limiter.limit("15/minute")
async def login(request: Request, body: AuthRequest):
    pool = await _get_pool(request)
    try:
        user = await authenticate_user(pool, body.email, body.password)
    except Exception as exc:
        print(f"[auth/login] DB error: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")

    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = create_access_token(user["id"], user["email"])
    return AuthResponse(access_token=token, user=user)


@app.get("/api/auth/me")
async def me(current_user: Dict[str, Any] = Depends(get_current_user)):
    return current_user


@app.get("/api/conversations")
async def get_conversations(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    pool = await _get_pool(request)
    try:
        conversations = await list_user_conversations(pool, current_user["id"])
        return {"conversations": conversations}
    except Exception:
        raise HTTPException(status_code=503, detail="Failed to load conversations.")


@app.post("/api/conversations")
async def create_conversation(
    request: Request,
    body: Optional[ConversationCreateRequest] = None,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    pool = await _get_pool(request)
    conv_id = str(uuid.uuid4())
    title = (body.title if body and body.title else "New Conversation").strip() or "New Conversation"
    try:
        conv = await ensure_conversation(pool, conv_id, current_user["id"], title=title)
        return conv
    except Exception:
        raise HTTPException(status_code=503, detail="Failed to create conversation.")


@app.get("/api/conversations/{conversation_id}/messages")
async def get_messages(
    conversation_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    pool = await _get_pool(request)
    try:
        messages = await get_conversation_messages(pool, conversation_id, current_user["id"])
        return {"conversation_id": conversation_id, "messages": messages}
    except LookupError:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    except PermissionError:
        raise HTTPException(status_code=403, detail="You do not have access to this conversation.")
    except Exception:
        raise HTTPException(status_code=503, detail="Failed to load messages.")


@app.post("/api/chat", response_model=ChatResponse)
@limiter.limit("20/minute")
async def chat(
    request: Request,
    req: ChatRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    # 1. Normalize whitespace & deterministic regex validation (before routing/RAG)
    normalized_query, validation_error = validate_query(req.query)
    if validation_error:
        raise HTTPException(status_code=400, detail=validation_error)

    pool = await _get_pool(request)
    conversation_id = req.conversation_id or req.thread_id or str(uuid.uuid4())

    try:
        await ensure_conversation(
            pool,
            conversation_id=conversation_id,
            user_id=current_user["id"],
            title=normalized_query[:60],
        )
    except PermissionError:
        raise HTTPException(status_code=403, detail="You do not have access to this conversation.")
    except Exception:
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")

    # 2. Deterministic intent router for exact conversational matches
    intent_name, intent_response = route_intent(normalized_query)
    if intent_name and intent_response is not None:
        intent_trace = [
            {
                "heading": "Intent & Query Guardrail",
                "text": f"Validation passed; matched conversational intent: {intent_name}",
            },
            {
                "heading": "Short-Circuit Response",
                "text": "Bypassed embedding, vector DB, and LLM generation",
            },
        ]
        try:
            await add_message(pool, conversation_id, "user", normalized_query)
            await add_message(
                pool,
                conversation_id,
                "assistant",
                intent_response,
                citations=[],
                workflow_trace=intent_trace,
            )
        except Exception:
            raise HTTPException(status_code=503, detail="Failed to persist conversation history.")

        return ChatResponse(
            answer=intent_response,
            citations=[],
            workflow_trace=intent_trace,
            thread_id=conversation_id,
            conversation_id=conversation_id,
        )

    # 3. Continue through existing RAG pipeline with persistent AsyncPostgresSaver
    rag_graph = getattr(request.app.state, "rag_graph", None)
    if rag_graph is None:
        raise HTTPException(status_code=503, detail="RAG workflow is not initialized.")

    try:
        config = {"configurable": {"thread_id": conversation_id}}
        initial_state = {
            "query": normalized_query,
            "use_web_search": req.use_web_search,
            "tavily_max_results": req.tavily_max_results,
            "pinecone_docs": [],
            "tavily_docs": [],
            "answer": "",
            "citations": [],
            "workflow_trace": [],
        }
        result = await rag_graph.ainvoke(initial_state, config=config)

        answer = result.get("answer", "")
        citations = result.get("citations", [])
        workflow_trace = result.get("workflow_trace", [])

        await add_message(pool, conversation_id, "user", normalized_query)
        await add_message(
            pool,
            conversation_id,
            "assistant",
            answer,
            citations=citations,
            workflow_trace=workflow_trace,
        )

        return ChatResponse(
            answer=answer,
            citations=citations,
            workflow_trace=workflow_trace,
            thread_id=conversation_id,
            conversation_id=conversation_id,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
@limiter.limit("5/minute")
async def upload_document(request: Request):
    raise HTTPException(
        status_code=403,
        detail="Document uploads are disabled for end users. Knowledge base ingestion is restricted to administrators.",
    )
