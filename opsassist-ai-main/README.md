# Enterprise IT Support Agentic RAG Chatbot

An agentic **Retrieval-Augmented Generation (RAG)** assistant for internal IT support. It combines an internal knowledge base (**ChromaDB** + HuggingFace `all-MiniLM-L6-v2` embeddings) with optional live web results (**Tavily**) through a **LangGraph** workflow, produces grounded answers with inline citations using **Groq** (via LiteLLM), and exposes a full execution trace inside a **React + Vite** chat UI.

---

## Features

- **Agentic LangGraph pipeline** — deterministic multi-node workflow with conditional routing, compiled with an in-memory `MemorySaver` checkpointer for per-session (`thread_id`) conversation state.
- **Two-stage retrieval**
  - **Internal KB (ChromaDB)** — PDF / DOCX / TXT documents chunked (`800` chars / `150` overlap), embedded with `all-MiniLM-L6-v2` (384-dim, cosine), and upserted idempotently using stable SHA-256 chunk IDs into a locally persistent **ChromaDB** collection.
  - **Live Web (Tavily, optional)** — toggled per query, automatically disabled when `TAVILY_API_KEY` is not set, and degrades gracefully on errors.
- **PII Guardrail** — regex-based redaction of emails, phone numbers, SSNs, credit cards, Aadhaar, and PAN before retrieval. The UI surfaces `pii_detected: true/false`.
- **Grounded synthesis with Groq primary LLM** — LiteLLM uses **Groq** (`openai/gpt-oss-120b`) as the primary model with optional Gemini/OpenRouter fallbacks, timeouts, retries, rate-limit handling, and a local in-memory exact-match cache (1-hour TTL).
- **Inline citations** — sources are numbered `[1]`, `[2]`, … in the prompt and rendered in the UI as `[KB-xx.x%]` / `[WB-xx.x%]` pills with cosine similarity scores.
- **Full observability** — every node appends a trace card (`heading` + `text`) showing retrieved chunk counts, average similarity, model used (and cache-hit status), and citation mapping.
- **Document upload & ingestion** — drag-and-drop upload from the UI (`POST /api/upload`) with automatic temporary file cleanup, or batch ingestion from the CLI.
- **React UI** — Demo Mode vs. Live API toggle, collapsible sidebars, citation filters, payload preview modal, session management (`thread_id`), and typing loader animation.

---

## Architecture

### Workflow Nodes

| Node | Responsibility |
|---|---|
| `pii_guardrail` | Detects and masks PII in the incoming query; records `pii_detected` in the trace. |
| `pinecone` (KB retrieval node) | Embeds the sanitized query and retrieves the top-K matching chunks from **ChromaDB** with cosine similarity % scores. |
| `web_search` | Conditionally (when `use_web_search=True` and `TAVILY_API_KEY` is configured) fetches live Tavily results. |
| `generate` | Combines KB + web context into a numbered prompt, calls LiteLLM (Groq primary + optional fallbacks + local cache), and returns a grounded answer, citations, and trace. |

### Data Flow

```text
Upload / CLI ingest                         Chat request
        │                                       │
        ▼                                       ▼
 load (.pdf/.txt/.docx)                 POST /api/chat
        │                                       │
 chunk (800 / overlap 150)             pii_guardrail (mask PII)
        │                                       │
 embed (all-MiniLM-L6-v2, 384d)        ChromaDB retrieval (top_k)
        │                                       │
 ChromaDB PersistentClient  ◄────────  web_search (Tavily, optional)
 (`backend/chroma_db`)                          │
                                          generate (Groq via LiteLLM)
                                                │
                                    answer + citations + workflow_trace
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph, LangChain |
| LLM Gateway | LiteLLM (Groq primary + optional Gemini/OpenRouter fallbacks + local cache) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` |
| Vector DB | ChromaDB (`PersistentClient`, cosine similarity) |
| Web Search | Tavily (optional) |
| Backend | FastAPI, Uvicorn, Pydantic |
| Evaluation | Deterministic IR metrics + DeepEval (optional Groq LLM judge) |
| Frontend | React 18, Vite 6, `lucide-react`, plain CSS |
| Package Manager | `uv` (Python), `npm` (Frontend) |

---

## Project Structure

```text
IT-Support-Agentic-RAG-ChatBot/
├── backend/
│   ├── api.py            # FastAPI app: /api/chat, /api/upload, /health, /v1/models, CORS
│   ├── config.py         # Env vars (loads backend/.env), Groq/fallback model config, ChromaDB settings
│   ├── graph.py          # LangGraph state, nodes, routing, LiteLLM cache/retry, compiled graph
│   ├── guardrails.py     # PII detection & masking regexes
│   ├── ingest.py         # Load -> chunk -> embed -> idempotent upsert into ChromaDB
│   ├── vector_db.py      # ChromaDB PersistentClient & cosine similarity search
│   ├── web_search.py     # Optional Tavily search wrapper with graceful fallback
│   ├── main.py           # CLI runner for quick testing
│   ├── data/             # Sample source documents (HR, remote work, security policies)
│   ├── tests/            # Automated pytest suite with mocked external APIs
│   └── eval/             # Reproducible RAG evaluation dataset, metrics, runner, and results
├── Frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── api.js
│       ├── config.js
│       ├── data.js
│       ├── styles.css
│       └── components/
│           ├── Header.jsx
│           ├── Sidebar.jsx
│           ├── ChatArea.jsx
│           ├── RightPanel.jsx
│           └── PayloadModal.jsx
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

---

## Evaluation Metrics & Results

A reproducible evaluation pipeline is included under `backend/eval/` using 16 questions grounded in the sample policy documents (`HR-Policy.pdf`, `Remote_Working_Policy.pdf`), including 3 unanswerable questions.

### Deterministic Retrieval Evaluation (`top_k=4`, `candidate_k=10`)
Evaluated on 13 answerable questions and 3 unanswerable questions (0 failures). Saved in `backend/eval/results/retrieval_results.json` and `backend/eval/results/retrieval_results.csv`.

| Metric | Baseline (ChromaDB) | Reranked (Vector + Lexical) |
|---|---|---|
| **Precision@4** | `0.9615` | `0.9808` |
| **Recall@4** | `1.0000` | `1.0000` |
| **MRR** | `1.0000` | `1.0000` |
| **Avg Latency (ms)** | `356.53` | `213.59` |
| **Failures** | `0` | `0` |

### DeepEval LLM-Judge Evaluation (Optional)
Configured in `backend/eval/run_eval.py --mode deepeval` using `deepeval==4.3.7` with `groq/openai/gpt-oss-120b` as the judge (`Faithfulness`, `AnswerRelevancy`, `ContextualPrecision`, `ContextualRecall`).

- In the latest `--limit 5 --delay 2.0` run, all 5 items hit Groq's on-demand `8000 TPM` rate limit (`429 RateLimitError`), so no judge scores were recorded.
- To run within free-tier limits, increase `--delay` (e.g., `--delay 15`) or pass `--limit 1`.

```powershell
# Run deterministic retrieval evaluation
uv run python backend/eval/run_eval.py --mode deterministic

# Run optional DeepEval LLM-judge evaluation
uv run python backend/eval/run_eval.py --mode deepeval --limit 1 --delay 15
```

---

## Getting Started

### Prerequisites

- Python **3.14+** and [`uv`](https://docs.astral.sh/uv/)
- Node.js **18+** and `npm`
- **Groq API key** (required for live LLM generation); **Tavily**, **Gemini**, and **OpenRouter** keys are optional.

### 1. Configure the Backend Environment

Copy `backend/.env.example` to `backend/.env`:

```env
# ChromaDB (Local Persistent Vector DB)
CHROMA_PATH=backend/chroma_db
CHROMA_COLLECTION_NAME=rag-index

# Primary LLM provider (Groq)
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

# Optional fallback LLM providers
GOOGLE_API_KEY=
OPENROUTER_API_KEY=

# Optional Tavily (Web Search - disabled if empty)
TAVILY_API_KEY=
```

### 2. Install Python Dependencies

```powershell
uv sync
```

### 3. Ingest Documents into ChromaDB

```powershell
uv run python backend/ingest.py
```

### 4. Run Automated Tests

```powershell
uv run pytest backend/tests/test_api_and_graph.py -v
```

### 5. Run the Backend (FastAPI)

```powershell
uv run uvicorn api:app --app-dir backend --reload --port 8000
```

- **API:** http://127.0.0.1:8000/
- **Swagger UI:** http://127.0.0.1:8000/docs

### 6. Run the Frontend

Copy `Frontend/.env.example` to `Frontend/.env`, then:

```powershell
cd Frontend
npm install
npm run dev
```

Open http://localhost:5173.

---

## API Reference

### `GET /health`
Returns `{ "status": "ok" }`.

### `POST /api/chat`
Request body fields:

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | string | — | User question (PII is masked before retrieval). |
| `thread_id` | string | `"session-1"` | Conversation/session ID for `MemorySaver`. |
| `use_web_search` | boolean | `true` | Enable Tavily web search (skipped if key missing). |
| `tavily_max_results` | integer (1–10) | `3` | Maximum web search results. |
| `top_k` | integer (1–10) | `null` | Preferred top-K field. |
| `pinecone_top_k` | integer (1–10) | `3` | Backward-compatible alias for `top_k`. |

### `POST /api/upload`
Upload and ingest a `.pdf`, `.txt`, or `.docx` file into ChromaDB. Temporary files are removed after ingestion.

```powershell
curl.exe -X POST http://localhost:8000/api/upload -F "file=@backend/data/HR-Policy.pdf"
```

---

## Guardrails

`backend/guardrails.py` scans every query before retrieval and replaces sensitive values with `[REDACTED_<TYPE>]`:

| PII Type | Example Pattern |
|---|---|
| `EMAIL` | `user@example.com` |
| `PHONE` | `555-123-4567` |
| `SSN` | `123-45-6789` |
| `CREDIT_CARD` | `1234 5678 9012 3456` |
| `AADHAAR` | `1234 5678 9012` |
| `PAN` | `ABCDE1234F` |

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'graph'` | Run uvicorn with `--app-dir backend`. |
| Changes to `backend/.env` not applied | Restart uvicorn (`--reload` only watches `.py` files). |
| `429 RateLimitError` during DeepEval | Groq on-demand tier has an 8000 TPM limit; increase `--delay` or use `--limit 1`. |
| CORS errors in production | Add your Vercel frontend URL to `allow_origins` in `backend/api.py`. |
#   o p s a s s i s t - a i  
 