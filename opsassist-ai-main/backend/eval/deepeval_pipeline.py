"""
DeepEval RAG Evaluation Pipeline for OpsAssist AI (IT Support Agentic RAG).

Evaluates the complete RAG pipeline end-to-end (pipeline-level first):
    Question -> Retriever -> Top-K Chunks -> Generator -> Generated Answer -> DeepEval Metrics

Features:
- ID-independent golden dataset (question + ideal_answer; optional metadata)
- Wired directly to existing OpsAssist AI retrieval & LangGraph generation
- Dual LLM judges: Gemini Flash (primary) + Groq llama-3.3-70b-versatile (backup)
- Primary DeepEval metrics: ContextualRecall, ContextualPrecision, Faithfulness, AnswerRelevancy
- Separate diagnostic metrics: Precision@K, claim-level breakdown, optional Actionability
- Cost & reliability controls: SHA-256 judge cache, exponential backoff, sequential mode, CSV resume, RUNS>=1
- Optional selective component-level debug mode for low-scoring questions
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

# Ensure backend/ is importable regardless of working directory
EVAL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVAL_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

load_dotenv(BACKEND_DIR / ".env")


def _clean_env(name: str, default: str) -> str:
    return os.getenv(name, default).strip().rstrip(",").strip()


# ==============================================================================
# Editable Top-Level Configuration
# ==============================================================================
GOLDEN_DATASET_PATH = _clean_env("GOLDEN_DATASET_PATH", str(EVAL_DIR / "golden_dataset.json"))
RESULTS_CSV_PATH = _clean_env("RESULTS_CSV_PATH", str(EVAL_DIR / "results" / "deepeval_results.csv"))
CACHE_PATH = _clean_env("JUDGE_CACHE_PATH", str(EVAL_DIR / "results" / "judge_cache.json"))

TOP_K = int(_clean_env("TOP_K", "5"))
RUNS = int(_clean_env("RUNS", "1"))

GOOGLE_API_KEY = _clean_env("GOOGLE_API_KEY", "")
GROQ_API_KEY = _clean_env("GROQ_API_KEY", "")
GEMINI_JUDGE_MODEL = _clean_env("GEMINI_JUDGE_MODEL", "gemini-3.5-flash-lite")
GROQ_JUDGE_MODEL = _clean_env("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")
JUDGE_PROVIDER = _clean_env("JUDGE_PROVIDER", "gemini").lower()
ENABLE_GROQ_FALLBACK = _clean_env("ENABLE_GROQ_FALLBACK", "true").lower() in ("1", "true", "yes")

SEQUENTIAL_EXECUTION = _clean_env("SEQUENTIAL_EXECUTION", "true").lower() in ("1", "true", "yes")
REQUEST_DELAY = float(_clean_env("REQUEST_DELAY", "1.0"))
MAX_RETRIES = int(_clean_env("MAX_RETRIES", "3"))

DEBUG_LOW_SCORE = _clean_env("DEBUG_LOW_SCORE", "true").lower() in ("1", "true", "yes")
RECALL_THRESHOLD = float(_clean_env("RECALL_THRESHOLD", "0.60"))
FAITHFULNESS_THRESHOLD = float(_clean_env("FAITHFULNESS_THRESHOLD", "0.70"))

# Experiment tracking metadata (stored in CSV rows)
EXPERIMENT_NAME = _clean_env("EXPERIMENT_NAME", "baseline")
CHUNK_SIZE = int(_clean_env("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(_clean_env("CHUNK_OVERLAP", "150"))
RERANKING_ENABLED = _clean_env("RERANKING_ENABLED", "false").lower() in ("1", "true", "yes")

PROMPT_VERSION = "v1.0"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("deepeval_pipeline")

# ==============================================================================
# Actual OpsAssist AI RAG Pipeline Integration
# ==============================================================================
_COMPILED_GRAPH = None


def _get_rag_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        from graph import compile_rag_graph

        _COMPILED_GRAPH = compile_rag_graph()
    return _COMPILED_GRAPH


def run_rag(question: str) -> dict[str, Any]:
    """Execute OpsAssist AI's actual retrieval + generation pipeline once.

    Reuses ``backend/vector_db.py`` (via ``backend/graph.py``) and Groq synthesis
    with ``use_web_search=False`` so evaluation measures the internal KB pipeline
    deterministically. Respects ``TOP_K`` by overriding ``vector_db.RAG_TOP_K``
    for the run.
    """
    import graph as rag_graph_module

    # Temporarily align graph's RAG_TOP_K with evaluation TOP_K without modifying graph.py
    prev_k = rag_graph_module.RAG_TOP_K
    rag_graph_module.RAG_TOP_K = TOP_K
    try:
        rag = _get_rag_graph()
        result = rag.invoke(
            {
                "query": question,
                "use_web_search": False,
                "tavily_max_results": 1,
                "pinecone_docs": [],
                "tavily_docs": [],
                "answer": "",
                "citations": [],
                "workflow_trace": [],
            }
        )
    finally:
        rag_graph_module.RAG_TOP_K = prev_k

    answer = result.get("answer", "")
    retrieved_chunks = [doc.get("content", "") for doc in result.get("pinecone_docs", [])]

    if not isinstance(answer, str) or not isinstance(retrieved_chunks, list):
        raise ValueError("run_rag() must return {'answer': str, 'retrieved_chunks': list[str]}.")

    return {
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
    }


# ==============================================================================
# Judge Models (Gemini Flash Primary + Groq Backup)
# ==============================================================================
from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM, GeminiModel  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402


class GroqJudgeLLM(DeepEvalBaseLLM):
    """Custom DeepEvalBaseLLM using Groq's OpenAI-compatible API at temperature=0."""

    def __init__(self, model_name: str = GROQ_JUDGE_MODEL, api_key: str = GROQ_API_KEY):
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing.")
        self.model_name = model_name
        self.api_key = api_key
        self._sync_client = None
        self._async_client = None

    def load_model(self):
        if self._sync_client is None:
            from openai import OpenAI

            self._sync_client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.groq.com/openai/v1",
            )
        return self._sync_client

    def _load_async_model(self):
        if self._async_client is None:
            from openai import AsyncOpenAI

            self._async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url="https://api.groq.com/openai/v1",
            )
        return self._async_client

    def generate(self, prompt: str, schema: Any = None) -> Any:
        client = self.load_model()
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        if schema is not None:
            return schema.model_validate_json(content)
        return content

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        client = self._load_async_model()
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        resp = await client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        if schema is not None:
            return schema.model_validate_json(content)
        return content

    def get_model_name(self) -> str:
        return f"groq/{self.model_name}"


class GeminiJudgeLLM(DeepEvalBaseLLM):
    """Gemini judge using google-genai v1beta API at temperature=0."""

    def __init__(self, model_name: str = GEMINI_JUDGE_MODEL, api_key: str = GOOGLE_API_KEY):
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is missing for Gemini judge.")
        self.model_name = model_name
        self.api_key = api_key
        self._client = None

    def load_model(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                api_key=self.api_key,
                http_options={"api_version": "v1alpha"},
            )
        return self._client

    def generate(self, prompt: str, schema: Any = None) -> Any:
        from google.genai import types

        client = self.load_model()
        cfg = types.GenerateContentConfig(temperature=0)
        if schema is not None:
            cfg.response_mime_type = "application/json"
            cfg.response_schema = schema
        resp = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=cfg,
        )
        text = resp.text or ""
        if schema is not None:
            return schema.model_validate_json(text)
        return text

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        import asyncio

        return await asyncio.to_thread(self.generate, prompt, schema)

    def get_model_name(self) -> str:
        return f"gemini/{self.model_name}"


def build_judge(provider: str) -> tuple[DeepEvalBaseLLM, str]:
    """Instantiate centralized judge model without altering metric logic."""
    if provider == "gemini":
        model = GeminiJudgeLLM(model_name=GEMINI_JUDGE_MODEL, api_key=GOOGLE_API_KEY)
        return model, f"gemini/{GEMINI_JUDGE_MODEL}"
    if provider == "groq":
        model = GroqJudgeLLM(model_name=GROQ_JUDGE_MODEL, api_key=GROQ_API_KEY)
        return model, f"groq/{GROQ_JUDGE_MODEL}"
    raise ValueError(f"Unsupported JUDGE_PROVIDER: '{provider}'. Use 'gemini' or 'groq'.")


# ==============================================================================
# Caching, Retries, and Error Classification
# ==============================================================================
def _is_permanent_error(exc: Exception) -> bool:
    """Do not retry or fall back on invalid API keys or malformed inputs."""
    msg = str(exc).lower()
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return True
    permanent_markers = (
        "invalid api key",
        "api_key_invalid",
        "incorrect api key",
        "authentication",
        "permission denied",
        "401",
        "403",
        "400 bad request",
    )
    return any(m in msg for m in permanent_markers)


class JudgeCache:
    """Persistent JSON cache keyed by full evaluation inputs + prompt/model version."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Corrupt cache file at %s; starting fresh cache.", self.path)

    @staticmethod
    def make_key(
        question: str,
        ideal_answer: str,
        retrieved_chunks: list[str],
        generated_answer: str,
        judge_id: str,
        metric_type: str,
    ) -> str:
        payload = json.dumps(
            {
                "question": question,
                "ideal_answer": ideal_answer,
                "retrieved_chunks": retrieved_chunks,
                "generated_answer": generated_answer,
                "judge_id": judge_id,
                "metric_type": metric_type,
                "prompt_version": PROMPT_VERSION,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        return self._data.get(key)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")


def _with_retry(fn, max_retries: int = MAX_RETRIES, base_delay: float = 1.5):
    """Execute fn with exponential backoff for transient rate limits / network errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if _is_permanent_error(exc) or attempt == max_retries:
                raise
            sleep_s = base_delay * (2**attempt)
            logger.warning(
                "Transient judge error (%s); retrying in %.1fs (%d/%d)...",
                type(exc).__name__,
                sleep_s,
                attempt + 1,
                max_retries,
            )
            time.sleep(sleep_s)
    raise last_exc  # pragma: no cover


def _call_judge_json(judge: DeepEvalBaseLLM, prompt: str) -> dict[str, Any]:
    """Invoke judge LLM and parse JSON safely."""
    raw = _with_retry(lambda: judge.generate(prompt))
    text = raw if isinstance(raw, str) else str(raw)
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Malformed judge JSON response: {text[:200]}")
    return json.loads(cleaned[start : end + 1])


# ==============================================================================
# Metric Evaluators (Primary DeepEval + Separate Diagnostics)
# ==============================================================================
def _run_deepeval_primary_metrics(
    question: str,
    ideal_answer: str,
    retrieved_chunks: list[str],
    generated_answer: str,
    judge: DeepEvalBaseLLM,
    judge_id: str,
    cache: JudgeCache,
) -> dict[str, Any]:
    """Run DeepEval's 4 primary metrics sequentially on the same pipeline output."""
    if not retrieved_chunks:
        return {
            "context_recall": 0.0,
            "context_precision": 0.0,
            "faithfulness": 0.0 if generated_answer.strip() else 1.0,
            "answer_relevancy": 0.0 if not generated_answer.strip() else None,
            "reasons": {"empty_retrieval": "No chunks retrieved."},
        }

    test_case = LLMTestCase(
        input=question,
        actual_output=generated_answer or "",
        expected_output=ideal_answer,
        retrieval_context=retrieved_chunks,
    )

    metrics = {
        "context_recall": ContextualRecallMetric(
            threshold=RECALL_THRESHOLD, model=judge, async_mode=not SEQUENTIAL_EXECUTION, include_reason=True
        ),
        "context_precision": ContextualPrecisionMetric(
            threshold=0.5, model=judge, async_mode=not SEQUENTIAL_EXECUTION, include_reason=True
        ),
        "faithfulness": FaithfulnessMetric(
            threshold=FAITHFULNESS_THRESHOLD, model=judge, async_mode=not SEQUENTIAL_EXECUTION, include_reason=True
        ),
        # Reference-free: AnswerRelevancyMetric uses only input and actual_output
        "answer_relevancy": AnswerRelevancyMetric(
            threshold=0.5, model=judge, async_mode=not SEQUENTIAL_EXECUTION, include_reason=True
        ),
    }

    scores: dict[str, Any] = {"reasons": {}}
    for name, metric in metrics.items():
        if name in ("faithfulness", "answer_relevancy") and not generated_answer.strip():
            scores[name] = 0.0
            scores["reasons"][name] = "Empty generated answer."
            continue

        # AnswerRelevancy is reference-free; do not pass ideal_answer/chunks into its cache key
        cache_key = cache.make_key(
            question=question,
            ideal_answer="" if name == "answer_relevancy" else ideal_answer,
            retrieved_chunks=[] if name == "answer_relevancy" else retrieved_chunks,
            generated_answer=generated_answer,
            judge_id=judge_id,
            metric_type=f"deepeval_{name}",
        )
        cached = cache.get(cache_key)
        if cached is not None:
            scores[name] = cached["score"]
            scores["reasons"][name] = cached.get("reason", "")
            continue

        tc = (
            LLMTestCase(input=question, actual_output=generated_answer)
            if name == "answer_relevancy"
            else test_case
        )
        logger.info("  -> Measuring DeepEval metric: %s", name)
        _with_retry(lambda m=metric, t=tc: m.measure(t))
        val = round(float(metric.score or 0.0), 4)
        reason = str(getattr(metric, "reason", "") or "")
        cache.set(cache_key, {"score": val, "reason": reason})
        scores[name] = val
        scores["reasons"][name] = reason
        if REQUEST_DELAY > 0:
            time.sleep(REQUEST_DELAY)

    return scores


def evaluate_precision_at_k(
    question: str,
    ideal_answer: str,
    retrieved_chunks: list[str],
    judge: DeepEvalBaseLLM,
    judge_id: str,
    cache: JudgeCache,
) -> float:
    """Diagnostic Precision@K = relevant retrieved chunks / total retrieved chunks."""
    if not retrieved_chunks:
        return 0.0
    key = cache.make_key(question, ideal_answer, retrieved_chunks, "", judge_id, "precision_at_k")
    cached = cache.get(key)
    if cached is not None:
        return float(cached["score"])

    numbered = "\n".join(f"[{i}] {c}" for i, c in enumerate(retrieved_chunks, start=1))
    prompt = (
        "You are evaluating retrieval relevance. Return STRICT JSON only:\n"
        '{"relevant_indices": [1, 2]}\n\n'
        f"Question: {question}\n"
        f"Reference Answer: {ideal_answer}\n"
        f"Retrieved Chunks:\n{numbered}\n\n"
        "List the 1-based indices of chunks that contain useful evidence for answering the question."
    )
    data = _call_judge_json(judge, prompt)
    indices = {
        int(i)
        for i in data.get("relevant_indices", [])
        if isinstance(i, (int, float, str)) and str(i).isdigit() and 1 <= int(i) <= len(retrieved_chunks)
    }
    score = round(len(indices) / len(retrieved_chunks), 4)
    cache.set(key, {"score": score, "relevant_indices": sorted(indices)})
    return score


def evaluate_claim_diagnostics(
    question: str,
    ideal_answer: str,
    retrieved_chunks: list[str],
    generated_answer: str,
    judge: DeepEvalBaseLLM,
    judge_id: str,
    cache: JudgeCache,
) -> dict[str, Any]:
    """Separate diagnostic layer reporting supported, missing, and unsupported_claim items."""
    key = cache.make_key(
        question, ideal_answer, retrieved_chunks, generated_answer, judge_id, "claim_diagnostics"
    )
    cached = cache.get(key)
    if cached is not None:
        return cached

    context_str = "\n\n".join(f"[Chunk {i}] {c}" for i, c in enumerate(retrieved_chunks, start=1)) or "NONE"
    prompt = (
        "Analyze claims strictly against Retrieved Chunks only (do NOT use outside knowledge). "
        "Label any generated claim lacking retrieved evidence as 'unsupported_claim'.\n"
        "Return STRICT JSON only:\n"
        "{\n"
        '  "supported_claims": [{"claim": "...", "evidence": "..."}],\n'
        '  "missing_claims": [{"claim": "...", "missing_info": "..."}],\n'
        '  "unsupported_claims": [{"claim": "...", "label": "unsupported_claim", "reason": "..."}]\n'
        "}\n\n"
        f"Question: {question}\n"
        f"Ideal Answer (for supported/missing recall analysis): {ideal_answer}\n"
        f"Generated Answer (for unsupported_claim analysis): {generated_answer}\n"
        f"Retrieved Chunks:\n{context_str}"
    )
    data = _call_judge_json(judge, prompt)
    result = {
        "supported_claims": data.get("supported_claims", []),
        "missing_claims": data.get("missing_claims", []),
        "unsupported_claims": data.get("unsupported_claims", []),
    }
    cache.set(key, result)
    return result


def evaluate_actionability(
    question: str,
    generated_answer: str,
    judge: DeepEvalBaseLLM,
    judge_id: str,
    cache: JudgeCache,
) -> dict[str, Any]:
    """Optional 5th metric: IT Support answer actionability & resolution quality."""
    if not generated_answer.strip():
        return {"actionability_score": 0.0, "reason": "Empty generated answer."}

    key = cache.make_key(question, "", [], generated_answer, judge_id, "actionability")
    cached = cache.get(key)
    if cached is not None:
        return cached

    prompt = (
        "You are an IT Support quality evaluator. Score the answer from 0.0 to 1.0 on:\n"
        "1. Actionable troubleshooting/policy steps\n"
        "2. Logical ordering\n"
        "3. Understandable to a normal user\n"
        "4. Addresses the user's actual IT problem\n"
        "5. Avoids unnecessary/irrelevant steps\n"
        "6. Recommends escalation to an IT administrator when appropriate\n\n"
        'Return STRICT JSON only: {"actionability_score": 0.85, "reason": "..."}\n\n'
        f"Question: {question}\n"
        f"Generated Answer: {generated_answer}"
    )
    data = _call_judge_json(judge, prompt)
    score = max(0.0, min(1.0, float(data.get("actionability_score", 0.0))))
    result = {
        "actionability_score": round(score, 4),
        "reason": str(data.get("reason", "")),
    }
    cache.set(key, result)
    return result


def debug_low_score_case(
    question: str,
    ideal_answer: str,
    retrieved_chunks: list[str],
    generated_answer: str,
    context_recall: float,
    faithfulness: float,
    judge: DeepEvalBaseLLM,
) -> str:
    """Selective component-level debugging only for low-scoring questions."""
    if context_recall >= RECALL_THRESHOLD and faithfulness >= FAITHFULNESS_THRESHOLD:
        return ""

    context_str = "\n\n".join(f"[Chunk {i}] {c}" for i, c in enumerate(retrieved_chunks, start=1)) or "NONE"
    prompt = (
        "Classify why this RAG run scored low into exactly one of: "
        "'Retrieval failure', 'Generation failure', 'Mixed failure', or 'Evaluation uncertainty'. "
        'Return STRICT JSON only: {"failure_type": "...", "explanation": "..."}\n\n'
        f"Question: {question}\nIdeal Answer: {ideal_answer}\n"
        f"Context Recall: {context_recall}, Faithfulness: {faithfulness}\n"
        f"Generated Answer: {generated_answer}\nRetrieved Chunks:\n{context_str}"
    )
    try:
        data = _call_judge_json(judge, prompt)
        return f"{data.get('failure_type', 'Evaluation uncertainty')}: {data.get('explanation', '')}"
    except Exception as exc:
        return f"Evaluation uncertainty: debug call failed ({type(exc).__name__})"


# ==============================================================================
# Dataset Validation, Incremental Resume, and Pipeline Runner
# ==============================================================================
CSV_FIELDNAMES = [
    "experiment_name",
    "chunk_size",
    "chunk_overlap",
    "top_k",
    "reranking_enabled",
    "question",
    "ideal_answer",
    "generated_answer",
    "retrieved_chunks",
    "context_recall",
    "context_precision",
    "precision_at_k",
    "faithfulness",
    "answer_relevancy",
    "actionability_score",
    "supported_claims",
    "missing_claims",
    "unsupported_claims",
    "judge_provider",
    "evaluation_status",
    "failure_explanation",
    "individual_run_scores",
    "run_std_dev",
]


def load_and_validate_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Golden dataset must be a non-empty JSON list.")
    for idx, item in enumerate(data):
        if not isinstance(item, dict) or not item.get("question") or not item.get("ideal_answer"):
            raise ValueError(f"Dataset item #{idx} must include non-empty 'question' and 'ideal_answer'.")
    return data


def _load_existing_results(csv_path: Path) -> dict[str, dict[str, str]]:
    if not csv_path.exists():
        return {}
    existing: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            q = row.get("question", "")
            if q:
                existing[q] = row
    return existing


def _save_all_results(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDNAMES})


def _evaluate_with_fallback(fn_with_judge):
    """Run judge evaluation with primary provider and optional Groq fallback on transient failure."""
    primary_judge, primary_id = build_judge(JUDGE_PROVIDER)
    try:
        return fn_with_judge(primary_judge, primary_id), primary_id
    except Exception as exc:
        if (
            JUDGE_PROVIDER == "gemini"
            and ENABLE_GROQ_FALLBACK
            and GROQ_API_KEY
            and not _is_permanent_error(exc)
        ):
            logger.warning("Primary Gemini judge failed (%s); falling back to Groq.", type(exc).__name__)
            backup_judge, backup_id = build_judge("groq")
            return fn_with_judge(backup_judge, backup_id), backup_id
        raise


def run_evaluation_pipeline(limit: Optional[int] = None) -> None:
    dataset = load_and_validate_dataset(Path(GOLDEN_DATASET_PATH))
    if limit is not None and limit > 0:
        dataset = dataset[:limit]
    csv_path = Path(RESULTS_CSV_PATH)
    cache = JudgeCache(Path(CACHE_PATH))

    existing_by_q = _load_existing_results(csv_path)
    ordered_rows: dict[str, dict[str, Any]] = dict(existing_by_q)

    logger.info("Loaded %d golden questions from %s", len(dataset), GOLDEN_DATASET_PATH)

    for idx, item in enumerate(dataset, start=1):
        question = item["question"]
        ideal_answer = item["ideal_answer"]

        prev = existing_by_q.get(question)
        if prev and prev.get("evaluation_status") == "success":
            logger.info("[%d/%d] Skipping already evaluated question.", idx, len(dataset))
            continue

        logger.info("[%d/%d] Evaluating: %s", idx, len(dataset), question[:80])
        try:
            logger.info("  -> Running RAG pipeline (retrieve + generate)...")
            rag_out = run_rag(question)
            generated_answer = rag_out["answer"]
            retrieved_chunks = rag_out["retrieved_chunks"]
            logger.info("  -> RAG done (%d chunks, %d chars answer)", len(retrieved_chunks), len(generated_answer))

            run_records: list[dict[str, Any]] = []
            used_judge_id = ""

            for run_idx in range(max(1, RUNS)):
                def _single_run(judge: DeepEvalBaseLLM, judge_id: str) -> dict[str, Any]:
                    primary = _run_deepeval_primary_metrics(
                        question, ideal_answer, retrieved_chunks, generated_answer, judge, judge_id, cache
                    )
                    p_at_k = evaluate_precision_at_k(
                        question, ideal_answer, retrieved_chunks, judge, judge_id, cache
                    )
                    claims = evaluate_claim_diagnostics(
                        question, ideal_answer, retrieved_chunks, generated_answer, judge, judge_id, cache
                    )
                    action = evaluate_actionability(
                        question, generated_answer, judge, judge_id, cache
                    )
                    debug_note = (
                        debug_low_score_case(
                            question,
                            ideal_answer,
                            retrieved_chunks,
                            generated_answer,
                            primary["context_recall"],
                            primary["faithfulness"],
                            judge,
                        )
                        if DEBUG_LOW_SCORE
                        else ""
                    )
                    return {
                        "primary": primary,
                        "precision_at_k": p_at_k,
                        "claims": claims,
                        "actionability": action,
                        "debug_note": debug_note,
                    }

                run_res, used_judge_id = _evaluate_with_fallback(_single_run)
                run_records.append(run_res)

            def _mean_std(vals: list[float]) -> tuple[float, float]:
                m = round(statistics.mean(vals), 4)
                s = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
                return m, s

            recalls = [r["primary"]["context_recall"] for r in run_records]
            precs = [r["primary"]["context_precision"] for r in run_records]
            patks = [r["precision_at_k"] for r in run_records]
            faiths = [r["primary"]["faithfulness"] for r in run_records]
            relevs = [r["primary"]["answer_relevancy"] for r in run_records]
            acts = [r["actionability"]["actionability_score"] for r in run_records]

            m_rec, s_rec = _mean_std(recalls)
            m_prec, s_prec = _mean_std(precs)
            m_patk, _ = _mean_std(patks)
            m_faith, s_faith = _mean_std(faiths)
            m_rel, s_rel = _mean_std(relevs)
            m_act, _ = _mean_std(acts)

            last = run_records[-1]
            ordered_rows[question] = {
                "experiment_name": EXPERIMENT_NAME,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "top_k": TOP_K,
                "reranking_enabled": RERANKING_ENABLED,
                "question": question,
                "ideal_answer": ideal_answer,
                "generated_answer": generated_answer,
                "retrieved_chunks": json.dumps(retrieved_chunks),
                "context_recall": m_rec,
                "context_precision": m_prec,
                "precision_at_k": m_patk,
                "faithfulness": m_faith,
                "answer_relevancy": m_rel,
                "actionability_score": m_act,
                "supported_claims": json.dumps(last["claims"]["supported_claims"]),
                "missing_claims": json.dumps(last["claims"]["missing_claims"]),
                "unsupported_claims": json.dumps(last["claims"]["unsupported_claims"]),
                "judge_provider": used_judge_id,
                "evaluation_status": "success",
                "failure_explanation": last["debug_note"],
                "individual_run_scores": json.dumps(
                    {
                        "context_recall": recalls,
                        "context_precision": precs,
                        "faithfulness": faiths,
                        "answer_relevancy": relevs,
                    }
                )
                if RUNS > 1
                else "",
                "run_std_dev": json.dumps(
                    {
                        "context_recall": s_rec,
                        "context_precision": s_prec,
                        "faithfulness": s_faith,
                        "answer_relevancy": s_rel,
                    }
                )
                if RUNS > 1
                else "",
            }
        except Exception as exc:
            logger.error("Evaluation failed for question '%s': %s", question[:60], exc)
            ordered_rows[question] = {
                "experiment_name": EXPERIMENT_NAME,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "top_k": TOP_K,
                "reranking_enabled": RERANKING_ENABLED,
                "question": question,
                "ideal_answer": ideal_answer,
                "evaluation_status": "failed",
                "failure_explanation": f"{type(exc).__name__}: {exc}",
            }

        # Incremental save after every question for safe resume
        _save_all_results(csv_path, [ordered_rows[q["question"]] for q in dataset if q["question"] in ordered_rows])

    _print_summary([ordered_rows[q["question"]] for q in dataset if q["question"] in ordered_rows], csv_path)


def _print_summary(rows: list[dict[str, Any]], csv_path: Path) -> None:
    ok = [r for r in rows if r.get("evaluation_status") == "success"]
    failed = len(rows) - len(ok)

    def avg(field: str) -> float:
        vals = [float(r[field]) for r in ok if r.get(field) not in ("", None)]
        return round(statistics.mean(vals), 4) if vals else 0.0

    print("\n================ DEEPEVAL SUMMARY ================")
    print(f"Total Questions       : {len(rows)}")
    print(f"Successfully Evaluated: {len(ok)}")
    print(f"Failed Evaluations    : {failed}")
    print(f"Average Context Recall    : {avg('context_recall')}")
    print(f"Average Context Precision : {avg('context_precision')}")
    print(f"Average Precision@K       : {avg('precision_at_k')}")
    print(f"Average Faithfulness      : {avg('faithfulness')}")
    print(f"Average Answer Relevancy  : {avg('answer_relevancy')}")
    print(f"Average Actionability     : {avg('actionability_score')}")
    print(f"Results saved to          : {csv_path}")
    print("==================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DeepEval RAG evaluation pipeline.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of golden questions to evaluate (e.g. --limit 3).",
    )
    args = parser.parse_args()
    run_evaluation_pipeline(limit=args.limit)
