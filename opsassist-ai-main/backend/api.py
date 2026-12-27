from pathlib import Path
import gc
import shutil
from contextlib import suppress
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from graph import rag_graph
from guardrails import validate_query
from intent_router import route_intent
from ingest import ingest_documents, LOADERS
from config import PINECONE_API_KEY
from vector_db import get_namespace_vector_count

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="RAG Backend API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Folder where uploaded files are saved before ingestion
UPLOAD_DIR = Path(__file__).parent / "data"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.on_event("startup")
def seed_pinecone_if_empty():
    """Auto-ingest sample docs in backend/data when Pinecone namespace is empty."""
    if not PINECONE_API_KEY:
        print("[startup] PINECONE_API_KEY not set; skipping auto-ingest.")
        return
    try:
        if get_namespace_vector_count() == 0 and any(UPLOAD_DIR.iterdir()):
            ingest_documents(str(UPLOAD_DIR))
    except Exception as exc:
        print(f"[startup] Auto-ingest skipped: {exc}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://frontend-one-chi-82.vercel.app",
    ],  # Tighten to your frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str
    thread_id: str = "session-1"
    use_web_search: bool = True
    tavily_max_results: int = Field(default=3, ge=1, le=10)
    top_k: Optional[int] = Field(default=None, ge=1, le=10)
    pinecone_top_k: int = Field(default=3, ge=1, le=10)


class ChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    workflow_trace: List[Dict[str, str]]  # <-- Updated to match {"heading", "text"} cards
    thread_id: str


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/v1/models")
def list_models():
    return {"status": "ok"}

@app.post("/api/chat", response_model=ChatResponse)
@limiter.limit("20/minute")
def chat(request: Request, req: ChatRequest):
    # 1. Normalize whitespace & deterministic regex validation (before routing/RAG)
    normalized_query, validation_error = validate_query(req.query)
    if validation_error:
        raise HTTPException(status_code=400, detail=validation_error)

    # 2. Deterministic intent router for exact conversational matches
    intent_name, intent_response = route_intent(normalized_query)
    if intent_name and intent_response is not None:
        return ChatResponse(
            answer=intent_response,
            citations=[],
            workflow_trace=[
                {
                    "heading": "Intent & Query Guardrail",
                    "text": f"Validation passed; matched conversational intent: {intent_name}",
                },
                {
                    "heading": "Short-Circuit Response",
                    "text": "Bypassed embedding, vector DB, and LLM generation",
                },
            ],
            thread_id=req.thread_id,
        )

    # 3. Continue through existing RAG pipeline
    try:
        config = {"configurable": {"thread_id": req.thread_id}}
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
        result = rag_graph.invoke(initial_state, config=config)

        return ChatResponse(
            answer=result.get("answer", ""),
            citations=result.get("citations", []),
            workflow_trace=result.get("workflow_trace", []),
            thread_id=req.thread_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
@limiter.limit("5/minute")
async def upload_document(request: Request, file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in LOADERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {', '.join(LOADERS.keys())}",
        )

    save_path = UPLOAD_DIR / file.filename
    try:
        with save_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        summary = ingest_documents(str(save_path))
        chunks = summary["chunks_ingested"] if isinstance(summary, dict) else 0

        return {
            "status": "success",
            "filename": file.filename,
            "chunks_ingested": chunks,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        file.file.close()
        # PDF/DOCX loaders may still hold the file handle open until garbage
        # collection; collect first, and never fail the request if cleanup fails.
        gc.collect()
        with suppress(OSError):
            save_path.unlink(missing_ok=True)