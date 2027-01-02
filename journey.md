# OpsAssist AI — Engineering Journey, Bugs & Fixes

This document records the real technical challenges, production bugs, and architectural trade-offs encountered while building, evaluating, and deploying **OpsAssist AI** (Enterprise IT Support Agentic RAG Chatbot) on **Render (512 MB Free Tier)**, **Vercel**, **Pinecone Serverless**, and **Neon PostgreSQL**.

---

## 1. Initial Deployment & Monorepo Path Issue
- **Problem:** Render build failed immediately with:
  ```text
  error: No pyproject.toml found in current directory or any parent directory
  ```
- **Cause:** The GitHub repository (`aditya90001/opassist_ai`) placed the project inside an `opsassist-ai-main/` subfolder rather than at the repo root.
- **Fix:** Updated the Render build and start commands to explicitly enter `opsassist-ai-main/` and `opsassist-ai-main/backend/`, and set Vercel's Root Directory to `opsassist-ai-main/Frontend`.

---

## 2. Render 512 MB RAM Limit & The Embedding Model Journey
This was the biggest infrastructure challenge in the project:

1. **Attempt 1 — Local PyTorch + `sentence-transformers/all-MiniLM-L6-v2`:**
   - **Problem:** Installing full `uv` dependencies pulled in CUDA + PyTorch (**3.8 GiB** build), and loading `all-MiniLM-L6-v2` in-process crashed Render with:
     ```text
     ==> Out of memory (used over 512Mi)
     ```
   - **Measurement:** Measured locally (`backend/vector_db.py`), loading `all-MiniLM-L6-v2` alone consumed **`487.1 MB` RSS** before accounting for FastAPI, LangGraph, LiteLLM, and `psycopg`.
2. **Attempt 2 — ChromaDB Built-in ONNX (`onnxruntime`):**
   - **Problem:** Build size dropped to **345 MiB**, but startup auto-ingestion of 81 chunks still spiked RAM past 512 MB on Render even after batching (`batch_size=8`).
3. **Attempt 3 — Hugging Face Inference API (`HF_TOKEN`):**
   - **Problem:** Calling `router.huggingface.co/hf-inference/...` returned **`HTTP 402`**:
     ```text
     Add a card and verify it with 3D Secure to get $0.10 in monthly Inference Providers credits
     ```
   - **Attempt 3b — Moving Backend to Hugging Face Spaces:** Verified that Hugging Face now restricts custom Docker Spaces to the **PRO plan ($9/month)**; free accounts are limited to Static Spaces.
4. **Final Production Solution — Google Gemini Embeddings (`gemini-embedding-001`):**
   - **Fix:** Switched `backend/vector_db.py` to `GeminiEmbeddings` calling `https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents` with `outputDimensionality=384` and pure-Python L2 normalization (`_l2_normalize`).
   - **Result:** **0 MB local ML RAM**, no credit card required, fits comfortably under Render's 512 MB limit, and all **81 chunks** from the 3 company PDFs were re-ingested into Pinecone in 33 seconds.

---

## 3. ChromaDB → Pinecone Serverless & The SDK Hang Bug
- **Problem (Ephemeral Storage):** Render's free tier wipes local disk (`backend/chroma_db/`) on every restart/redeploy.
- **Migration:** Migrated vector storage to **Pinecone Serverless** (`opsassist-rag-index`, `dimension=384`, `metric=cosine`, `aws/us-east-1`) with batched upserts and deterministic SHA-256 chunk IDs in `backend/ingest.py`.
- **Bug (`pinecone==11.1.0` Hang):** When `torch`, `litellm`, or `deepeval` were imported in the same Python 3.14 Windows process, calling `pc.Index(index_name)` or `pc.describe_index()` stalled indefinitely with no timeout.
- **Fix:** Added `_resolve_index_host()` (`requests.get` with `timeout=10`) and replaced `idx.query()` in `search_pinecone()` with a direct REST call to `https://<host>/query` using `requests.post(..., timeout=(3, 10))`. Queries now complete reliably in under 1 second.

---

## 4. Neon PostgreSQL Persistent Memory (`AsyncPostgresSaver`) & Bugs
Replaced in-memory `MemorySaver` with **`AsyncPostgresSaver`** + **`psycopg_pool.AsyncConnectionPool`** and added JWT authentication (`users`, `conversations`, `messages` tables in `backend/db.py`).

Along the way, we hit and fixed **4 real bugs**:

1. **Bug 1 — Windows `ProactorEventLoop` Crash:**
   - *Error:* `Psycopg cannot use the 'ProactorEventLoop' to run in async mode.`
   - *Fix:* Set `asyncio.WindowsSelectorEventLoopPolicy()` on `win32` in `backend/api.py` and used `loop_factory=asyncio.SelectorEventLoop` in `backend/tests/test_persistence_and_auth.py`.
2. **Bug 2 — Multi-Statement DDL Error in `psycopg` v3:**
   - *Error:* `psycopg.errors.SyntaxError: cannot insert multiple commands into a prepared statement` inside `init_app_tables()`.
   - *Fix:* Split the `CREATE TABLE` and `CREATE INDEX` statements into a list and executed each one individually.
3. **Bug 3 — Render Port Scan Timeout:**
   - *Error:* `Port scan timeout reached, no open ports detected` because FastAPI `lifespan` awaited Neon setup and Pinecone seeding *before* reaching `yield` (Uvicorn only binds `$PORT` after `yield`).
   - *Fix:* Launched `_init_db_and_seed(app)` as an `asyncio.create_task` so `lifespan` yields immediately, and added `_ensure_initialized(request)` so incoming API requests cleanly await initialization if still running.
4. **Bug 4 — `503 Database temporarily unavailable` & Slow Sign-Up:**
   - *Cause:* Neon's free serverless compute suspends idle connections, leaving stale sockets in the pool, and Pinecone startup seeding was blocking `/api/auth/register`.
   - *Fix:*
     - Separated Pinecone seeding into its own `app.state.seed_task` outside `init_task` so auth endpoints never wait on Pinecone.
     - Configured `AsyncConnectionPool` with `check=AsyncConnectionPool.check_connection`, `max_lifetime=300.0`, `max_idle=120.0`, and `connect_timeout=15` to automatically detect and replace dead Neon connections.

---

## 5. Production Security, Guardrails & Company-Controlled KB
- **Input Validation & Fast Intent Routing:** Added `validate_query()` (`backend/guardrails.py`) and `route_intent()` (`backend/intent_router.py`) using stdlib `re` before RAG: rejects empty/control-char/over-length (`> 2,000` chars) queries with `400`, blocks prompt-injection patterns (`IGNORE_INSTRUCTIONS`, `SYSTEM_PROMPT_EXTRACT`, `ROLE_HIJACK`, `JAILBREAK_MARKER`), and short-circuits standalone greetings/thanks/farewells without calling embeddings, Pinecone, or the LLM.
- **Output PII Scrubbing & Rate Limiting:** Added `mask_pii()` on generated LLM answers in `backend/graph.py` and `slowapi` rate limits (`20/minute` on `/api/chat`, `5/minute` on `/api/upload`).
- **Company-Controlled Knowledge Base:** Removed the document upload UI/dropzone from the React frontend (`Frontend/src/components/Sidebar.jsx`, `App.jsx`, `api.js`) and locked `POST /api/upload` on the backend to return **`403 Forbidden`**, keeping `backend/ingest.py` strictly for administrator CLI ingestion.

---

## 6. DeepEval Pipeline-Level Evaluation (`25 / 25` Questions)
Built `backend/eval/deepeval_pipeline.py` with an ID-independent 25-question `golden_dataset.json`, SHA-256 `JudgeCache`, exponential backoff, and incremental CSV resume.

- **Bugs Fixed During Evaluation:**
  - **`.env` trailing comma:** `RUNS=1,` caused `ValueError` → added `_clean_env()`.
  - **`google-genai` / `tenacity` Windows lock:** `uv pip install google-genai` failed removing `tenacity-9.2.1.dist-info` (`Access is denied`) → installed `google-genai` with `--no-deps` and repaired `tenacity==9.2.1`.
  - **Judge Model `404` & Groq `100 RPD` Limit:** `gemini-2.5-flash` on `v1beta` returned `404` for the configured key and fallback `llama-3.3-70b-versatile` hit `404` / Groq's `100 RPD` limit → updated `GeminiJudgeLLM` to `gemini-3.5-flash-lite` on `v1alpha` (`200 OK`).
- **Final Results (`25 / 25` Evaluated, `0` Failures, `TOP_K=5`):**
  - **Context Recall:** `0.9600`
  - **Context Precision:** `0.7967`
  - **Precision@5** *(diagnostic)*: `0.2400` *(low because most policy answers live in 1–2 chunks while `TOP_K=5` fetches 3–4 neighboring chunks)*
  - **Faithfulness:** `1.0000`
  - **Answer Relevancy:** `0.9884`
  - **Actionability:** `0.6976`

---

## 7. Final Verification Summary
- **Backend Automated Tests:** **30 passed, 1 skipped** (`test_embeddings.py`, `test_pinecone_vector_db.py`, `test_validation_and_intent.py`, `test_api_and_graph.py`, `test_persistence_and_auth.py` — including live Neon PostgreSQL restart & cross-user isolation tests).
- **Frontend Production Build:** `vite build` succeeded cleanly.
