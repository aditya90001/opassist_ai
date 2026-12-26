# RAG Evaluation Pipeline

This folder provides a reproducible evaluation pipeline for the IT Support Agentic RAG Chatbot.

## Files
- `eval_dataset.json`: 16 evaluation questions grounded in the sample policy documents (`HR-Policy.pdf`, `Remote_Working_Policy.pdf`), including 3 unanswerable questions.
- `metrics.py`: Deterministic retrieval metrics (`Precision@K`, `Recall@K`, `MRR`) and a lightweight lexical reranker (`rerank_lexical`).
- `run_eval.py`: CLI runner separating deterministic retrieval evaluation from optional DeepEval LLM-judge evaluation.

## Metrics & Limitations
- **Precision@K**: Fraction of top-K retrieved chunks whose `source` matches `relevant_sources`. *Limitation*: source-level matching does not verify whether a specific chunk contains the exact answer sentence.
- **Recall@K**: Fraction of unique `relevant_sources` found within top-K. *Limitation*: with 1 relevant PDF per question, recall is binary (`0` or `1`).
- **MRR (Mean Reciprocal Rank)**: `1 / rank` of the first retrieved chunk from a relevant source.
- **Baseline vs. Reranked**: Compares raw ChromaDB cosine retrieval (`top_k=4`) against fetching `candidate_k=10` and reranking with `0.7 * vector_score + 0.3 * query_token_overlap`. *Limitation*: lexical overlap is faster and offline, but weaker than a neural cross-encoder.
- **DeepEval LLM-Judge (optional)**: Uses `GROQ_MODEL` via LiteLLM to compute `Faithfulness`, `AnswerRelevancy`, `ContextualPrecision`, and `ContextualRecall` with configurable rate-limiting (`--delay`). *Limitation*: LLM judges can be rate-limited and introduce judge-model variance.

## Commands
```powershell
# Deterministic retrieval evaluation (no LLM calls, saves JSON & CSV)
uv run python backend/eval/run_eval.py --mode deterministic

# Optional DeepEval LLM-Judge evaluation (requires: uv add --dev deepeval)
uv run python backend/eval/run_eval.py --mode deepeval --limit 5 --delay 2.0
```

## Latest Actual Results

### Deterministic Retrieval Evaluation (`top_k=4`, `candidate_k=10`)
Saved in `backend/eval/results/retrieval_results.json` and `backend/eval/results/retrieval_results.csv` (13 answerable, 3 unanswerable, 0 failures):

| Metric | Baseline (ChromaDB) | Reranked (Vector + Lexical) |
|---|---|---|
| **Precision@4** | `0.9615` | `0.9808` |
| **Recall@4** | `1.0000` | `1.0000` |
| **MRR** | `1.0000` | `1.0000` |
| **Avg Latency (ms)** | `356.53` | `213.59` |
| **Failures** | `0` | `0` |

### DeepEval LLM-Judge Evaluation (`--limit 5 --delay 2.0`)
Saved in `backend/eval/results/deepeval_results.json` using `judge_model: groq/openai/gpt-oss-120b` (`deepeval==4.3.7`).

All 5 questions (`q01`–`q05`) encountered Groq's on-demand token-per-minute limit (`429 RateLimitError: Limit 8000 TPM`), so no judge scores were recorded. To complete a DeepEval run under free-tier limits, increase `--delay` (e.g., `--delay 15`) or run one question at a time (`--limit 1`).
