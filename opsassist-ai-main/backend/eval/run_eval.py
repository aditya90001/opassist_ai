"""
Reproducible RAG evaluation runner.

Modes:
  - deterministic (default): Evaluates ChromaDB baseline vs. lexical-reranked
    retrieval using Precision@K, Recall@K, and MRR. No LLM calls, no API cost.
  - deepeval (optional): Runs DeepEval metrics (Faithfulness, AnswerRelevancy,
    ContextualPrecision, ContextualRecall) using Groq as the LLM judge with
    configurable rate limiting. Requires `deepeval` installed and GROQ_API_KEY.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVAL_DIR.parent
RESULTS_DIR = EVAL_DIR / "results"
DATASET_PATH = EVAL_DIR / "eval_dataset.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from metrics import mrr, precision_at_k, recall_at_k, rerank_lexical  # noqa: E402
from vector_db import search_chroma  # noqa: E402


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_deterministic_eval(top_k: int = 4, candidate_k: int = 10) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset()

    per_question = []
    answerable_rows = []
    failures = []

    for item in dataset:
        qid = item["id"]
        query = item["question"]
        relevant = item.get("relevant_sources", [])
        answerable = bool(item.get("answerable", True))

        t0 = time.perf_counter()
        try:
            baseline_docs, _ = search_chroma(query, top_k=top_k)
            base_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            t1 = time.perf_counter()
            candidate_docs, _ = search_chroma(query, top_k=candidate_k)
            reranked_docs = rerank_lexical(query, candidate_docs, top_k=top_k)
            rerank_latency_ms = round((time.perf_counter() - t1) * 1000, 2)

            base_sources = [d["title"] for d in baseline_docs]
            rerank_sources = [d["title"] for d in reranked_docs]

            row = {
                "id": qid,
                "answerable": answerable,
                "question": query,
                "relevant_sources": relevant,
                "baseline_sources": base_sources,
                "reranked_sources": rerank_sources,
                "baseline_precision_at_k": precision_at_k(base_sources, relevant, top_k) if answerable else None,
                "baseline_recall_at_k": recall_at_k(base_sources, relevant, top_k) if answerable else None,
                "baseline_mrr": mrr(base_sources, relevant) if answerable else None,
                "reranked_precision_at_k": precision_at_k(rerank_sources, relevant, top_k) if answerable else None,
                "reranked_recall_at_k": recall_at_k(rerank_sources, relevant, top_k) if answerable else None,
                "reranked_mrr": mrr(rerank_sources, relevant) if answerable else None,
                "baseline_latency_ms": base_latency_ms,
                "reranked_latency_ms": rerank_latency_ms,
                "error": None,
            }
            per_question.append(row)
            if answerable:
                answerable_rows.append(row)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            failures.append({"id": qid, "error": err})
            per_question.append({"id": qid, "answerable": answerable, "question": query, "error": err})

    def _avg(key: str) -> float:
        vals = [r[key] for r in answerable_rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    aggregate = {
        "mode": "deterministic",
        "top_k": top_k,
        "candidate_k": candidate_k,
        "total_questions": len(dataset),
        "answerable_questions": len(answerable_rows),
        "unanswerable_questions": len(dataset) - len(answerable_rows),
        "failures": len(failures),
        "baseline": {
            "precision_at_k": _avg("baseline_precision_at_k"),
            "recall_at_k": _avg("baseline_recall_at_k"),
            "mrr": _avg("baseline_mrr"),
            "avg_latency_ms": _avg("baseline_latency_ms"),
        },
        "reranked": {
            "precision_at_k": _avg("reranked_precision_at_k"),
            "recall_at_k": _avg("reranked_recall_at_k"),
            "mrr": _avg("reranked_mrr"),
            "avg_latency_ms": _avg("reranked_latency_ms"),
        },
    }

    output = {"aggregate": aggregate, "results": per_question, "errors": failures}
    json_path = RESULTS_DIR / "retrieval_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    csv_path = RESULTS_DIR / "retrieval_results.csv"
    fieldnames = [
        "id",
        "answerable",
        "baseline_precision_at_k",
        "baseline_recall_at_k",
        "baseline_mrr",
        "reranked_precision_at_k",
        "reranked_recall_at_k",
        "reranked_mrr",
        "baseline_latency_ms",
        "reranked_latency_ms",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per_question)

    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")
    print(json.dumps(aggregate, indent=2))
    return output


def run_deepeval(top_k: int = 4, delay_sec: float = 2.0, limit: int | None = None) -> dict:
    """Optional DeepEval LLM-judge evaluation using Groq."""
    try:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
        )
        from deepeval.models import DeepEvalBaseLLM
        from deepeval.test_case import LLMTestCase
    except ImportError as exc:
        raise RuntimeError(
            "DeepEval is not installed. Run: uv add --dev deepeval"
        ) from exc

    import litellm
    from config import GROQ_MODEL, LLM_MAX_RETRIES, LLM_TIMEOUT
    from graph import rag_graph

    class GroqDeepEvalLLM(DeepEvalBaseLLM):
        def __init__(self, model_name: str):
            self.model_name = model_name

        def load_model(self):
            return self.model_name

        def generate(self, prompt: str) -> str:
            resp = litellm.completion(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                timeout=LLM_TIMEOUT,
                num_retries=LLM_MAX_RETRIES,
            )
            return resp.choices[0].message.content

        async def a_generate(self, prompt: str) -> str:
            return self.generate(prompt)

        def get_model_name(self) -> str:
            return self.model_name

    judge = GroqDeepEvalLLM(GROQ_MODEL)
    metrics = [
        FaithfulnessMetric(model=judge, threshold=0.7),
        AnswerRelevancyMetric(model=judge, threshold=0.7),
        ContextualPrecisionMetric(model=judge, threshold=0.7),
        ContextualRecallMetric(model=judge, threshold=0.7),
    ]

    dataset = load_dataset()
    if limit is not None:
        dataset = dataset[:limit]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in dataset:
        qid = item["id"]
        t0 = time.perf_counter()
        try:
            docs, _ = search_chroma(item["question"], top_k=top_k)
            rag_res = rag_graph.invoke(
                {
                    "query": item["question"],
                    "use_web_search": False,
                    "tavily_max_results": 2,
                    "pinecone_docs": [],
                    "tavily_docs": [],
                    "answer": "",
                    "citations": [],
                    "workflow_trace": [],
                },
                config={"configurable": {"thread_id": f"eval-{qid}"}},
            )
            tc = LLMTestCase(
                input=item["question"],
                actual_output=rag_res.get("answer", ""),
                expected_output=item.get("expected_answer", ""),
                retrieval_context=[d["content"] for d in docs],
            )
            scores = {}
            for m in metrics:
                m.measure(tc)
                scores[m.__class__.__name__] = m.score
                if delay_sec > 0:
                    time.sleep(delay_sec)
            rows.append({
                "id": qid,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                **scores,
                "error": None,
            })
        except Exception as exc:
            rows.append({"id": qid, "error": f"{type(exc).__name__}: {exc}"})

    out_path = RESULTS_DIR / "deepeval_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"judge_model": GROQ_MODEL, "results": rows}, f, indent=2)
    print(f"Saved DeepEval results: {out_path}")
    return {"judge_model": GROQ_MODEL, "results": rows}


def main():
    parser = argparse.ArgumentParser(description="RAG Evaluation Pipeline")
    parser.add_argument("--mode", choices=["deterministic", "deepeval"], default="deterministic")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--delay", type=float, default=2.0, help="Rate-limit delay (s) for DeepEval")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on questions for DeepEval")
    args = parser.parse_args()

    if args.mode == "deterministic":
        run_deterministic_eval(top_k=args.top_k, candidate_k=args.candidate_k)
    else:
        run_deepeval(top_k=args.top_k, delay_sec=args.delay, limit=args.limit)


if __name__ == "__main__":
    main()
