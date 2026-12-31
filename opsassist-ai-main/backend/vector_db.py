import math
import os
import threading
from typing import Any

import requests

from config import (
    EMBED_MODEL,
    HF_TOKEN,
    PINECONE_API_KEY,
    PINECONE_CLOUD,
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
    PINECONE_REGION,
    RAG_TOP_K,
)

EXPECTED_EMBED_DIM = 384


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


class SentenceTransformerEmbeddings:
    """Thread-safe lazy wrapper for ``sentence-transformers/all-MiniLM-L6-v2``.

    - When ``HF_TOKEN`` is configured (recommended on Render 512 MB), calls the
      Hugging Face Inference API so PyTorch/CUDA are never loaded into RAM.
    - Otherwise loads ``SentenceTransformer`` once per process locally.
    Produces 384-dimensional L2-normalized vectors and fails loudly on errors.
    """

    def __init__(self, model_name: str = EMBED_MODEL, expected_dim: int = EXPECTED_EMBED_DIM):
        self.model_name = model_name
        self.expected_dim = expected_dim
        self._model = None
        self._lock = threading.Lock()

    def _hf_token(self) -> str:
        if os.getenv("USE_LOCAL_EMBEDDINGS", "").lower() in ("1", "true", "yes"):
            return ""
        return (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or HF_TOKEN or "").strip()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def _validate_dim(self, dim: int) -> None:
        if dim != self.expected_dim:
            raise ValueError(
                f"Expected {self.expected_dim}-dim embeddings from '{self.model_name}', got {dim}."
            )

    def _embed_via_hf_api(self, texts: list[str]) -> list[list[float]]:
        token = self._hf_token()
        url = f"https://router.huggingface.co/hf-inference/models/{self.model_name}/pipeline/feature-extraction"
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json={"inputs": texts, "options": {"wait_for_model": True}},
            timeout=30,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Hugging Face Inference API failed (HTTP {resp.status_code}): {resp.text[:200]}"
            )
        raw = resp.json()
        if not isinstance(raw, list) or len(raw) != len(texts):
            raise ValueError("Unexpected response shape from Hugging Face Inference API.")

        normalized: list[list[float]] = []
        for row in raw:
            # Handle token-level 2D output if returned instead of pooled 1D vector
            if row and isinstance(row[0], list):
                dim = len(row[0])
                vec = [sum(tok[i] for tok in row) / len(row) for i in range(dim)]
            else:
                vec = [float(x) for x in row]
            self._validate_dim(len(vec))
            normalized.append(_l2_normalize(vec))
        return normalized

    def embed_query(self, text: str) -> list[float]:
        if self._hf_token():
            return self._embed_via_hf_api([text])[0]
        model = self._get_model()
        vec = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        self._validate_dim(int(vec.shape[0]))
        return vec.tolist()

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        if self._hf_token():
            out: list[list[float]] = []
            for i in range(0, len(texts), batch_size):
                out.extend(self._embed_via_hf_api(texts[i : i + batch_size]))
            return out
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        self._validate_dim(int(vectors.shape[1]))
        return vectors.tolist()


embeddings = SentenceTransformerEmbeddings(model_name=EMBED_MODEL)

# Thread-safe singleton Pinecone client & index cache (reused across requests)
_pc_lock = threading.Lock()
_pc_client = None
_pc_index = None
_pc_index_name: str | None = None


def _get_pinecone_client():
    """Return a cached Pinecone client instance."""
    global _pc_client
    if not PINECONE_API_KEY:
        raise ValueError(
            "PINECONE_API_KEY is not configured. Set it in backend/.env or environment variables."
        )
    if _pc_client is None:
        with _pc_lock:
            if _pc_client is None:
                from pinecone import Pinecone

                _pc_client = Pinecone(api_key=PINECONE_API_KEY)
    return _pc_client


def _list_index_names(pc) -> set[str]:
    """Handle Pinecone SDK list_indexes() return shapes safely."""
    raw = pc.list_indexes()
    if hasattr(raw, "names"):
        return set(raw.names())
    names = set()
    for item in raw:
        if isinstance(item, dict) and "name" in item:
            names.add(item["name"])
        elif hasattr(item, "name"):
            names.add(item.name)
    return names


def ensure_index_exists(
    index_name: str | None = None,
    dimension: int = EXPECTED_EMBED_DIM,
    metric: str = "cosine",
    cloud: str | None = None,
    region: str | None = None,
) -> str:
    """Create the Pinecone serverless index once if it does not already exist."""
    target_index = index_name or PINECONE_INDEX_NAME
    pc = _get_pinecone_client()
    existing = _list_index_names(pc)

    if target_index not in existing:
        from pinecone import ServerlessSpec

        pc.create_index(
            name=target_index,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(
                cloud=cloud or PINECONE_CLOUD,
                region=region or PINECONE_REGION,
            ),
        )
    return target_index


def _resolve_index_host(target_index: str) -> str:
    """Resolve Pinecone data-plane host via explicit env var or control-plane REST with timeout."""
    env_host = os.getenv("PINECONE_HOST", "").strip()
    if env_host:
        return env_host
    resp = requests.get(
        f"https://api.pinecone.io/indexes/{target_index}",
        headers={"Api-Key": PINECONE_API_KEY or ""},
        timeout=10,
    )
    if resp.status_code == 200:
        host = resp.json().get("host", "")
        if host:
            return host
    raise RuntimeError(
        f"Unable to resolve Pinecone host for '{target_index}' (HTTP {resp.status_code}): {resp.text[:200]}"
    )


def get_index(index_name: str | None = None):
    """Return a cached Pinecone Index connection (never creates an index per request)."""
    global _pc_index, _pc_index_name
    target_index = index_name or PINECONE_INDEX_NAME
    if _pc_index is None or _pc_index_name != target_index:
        with _pc_lock:
            if _pc_index is None or _pc_index_name != target_index:
                pc = _get_pinecone_client()
                host = _resolve_index_host(target_index)
                _pc_index = pc.Index(host=host)
                _pc_index_name = target_index
    return _pc_index


def get_namespace_vector_count(
    namespace: str | None = None,
    index_name: str | None = None,
) -> int:
    """Return vector count for the target namespace (0 if absent)."""
    target_ns = namespace if namespace is not None else PINECONE_NAMESPACE
    index = get_index(index_name=index_name)
    stats = index.describe_index_stats()
    namespaces = (stats or {}).get("namespaces") or {}
    if hasattr(stats, "namespaces") and stats.namespaces:
        namespaces = stats.namespaces
    ns_info = namespaces.get(target_ns)
    if ns_info is None:
        return 0
    if isinstance(ns_info, dict):
        return int(ns_info.get("vector_count", 0))
    return int(getattr(ns_info, "vector_count", 0))


def delete_document_vectors(
    source: str,
    namespace: str | None = None,
    index_name: str | None = None,
) -> None:
    """Delete all vectors belonging to a given source document filename."""
    target_ns = namespace if namespace is not None else PINECONE_NAMESPACE
    index = get_index(index_name=index_name)
    index.delete(filter={"source": {"$eq": source}}, namespace=target_ns)


def _extract_matches(results: Any) -> list[dict]:
    """Normalize Pinecone query response into a list of match dicts."""
    if results is None:
        return []
    matches = results.get("matches", []) if isinstance(results, dict) else getattr(results, "matches", [])
    normalized = []
    for m in matches or []:
        if isinstance(m, dict):
            normalized.append({
                "id": m.get("id", ""),
                "score": float(m.get("score", 0.0)),
                "metadata": m.get("metadata") or {},
            })
        else:
            normalized.append({
                "id": getattr(m, "id", ""),
                "score": float(getattr(m, "score", 0.0)),
                "metadata": getattr(m, "metadata", None) or {},
            })
    return normalized


def search_pinecone(
    query: str,
    top_k: int = RAG_TOP_K,
    namespace: str | None = None,
    metadata_filter: dict[str, Any] | None = None,
    index_name: str | None = None,
) -> tuple[list[dict], dict]:
    """Retrieve top-k chunks from Pinecone serverless with cosine similarity scores and trace."""
    target_index = index_name or PINECONE_INDEX_NAME
    target_ns = namespace if namespace is not None else PINECONE_NAMESPACE

    if top_k <= 0:
        return [], {
            "heading": "Pinecone Vector Retrieval",
            "text": f"Found 0 chunks from index '{target_index}' (namespace='{target_ns}', top_k={top_k})",
        }

    query_embedding = embeddings.embed_query(query)
    if len(query_embedding) != EXPECTED_EMBED_DIM:
        raise ValueError(
            f"Query embedding dimension mismatch: expected {EXPECTED_EMBED_DIM}, got {len(query_embedding)}."
        )

    try:
        # Use Pinecone's data-plane REST endpoint directly so the query has
        # an explicit connection/read timeout instead of relying on SDK defaults.
        host = _resolve_index_host(target_index).strip().rstrip("/")
        if host.startswith("https://"):
            query_url = f"{host}/query"
        elif host.startswith("http://"):
            query_url = f"https://{host.removeprefix('http://')}/query"
        else:
            query_url = f"https://{host}/query"

        payload: dict[str, Any] = {
            "vector": query_embedding,
            "topK": top_k,
            "includeMetadata": True,
            "namespace": target_ns,
        }
        if metadata_filter:
            payload["filter"] = metadata_filter

        response = requests.post(
            query_url,
            headers={
                "Api-Key": PINECONE_API_KEY,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json=payload,
            timeout=(3, 10),  # connect timeout, read timeout
        )
        response.raise_for_status()
        results = response.json()
    except Exception as exc:
        return [], {
            "heading": "Pinecone Vector Retrieval",
            "text": f"Retrieval failed on index '{target_index}' ({type(exc).__name__})",
        }

    matches = _extract_matches(results)
    if not matches:
        return [], {
            "heading": "Pinecone Vector Retrieval",
            "text": f"Found 0 chunks from index '{target_index}' (namespace='{target_ns}')",
        }

    formatted = []
    for match in matches:
        meta = match["metadata"]
        score = match["score"]
        pct = round(max(0.0, min(1.0, score)) * 100, 1)
        formatted.append({
            "source_type": "pinecone",
            "title": meta.get("source", "Internal Document"),
            "page": meta.get("page", "N/A"),
            "content": meta.get("text", ""),
            "score_pct": pct,
            "category": meta.get("category"),
            "document_type": meta.get("document_type"),
            "chunk_id": meta.get("chunk_id") or match["id"],
        })

    avg_score = round(sum(d["score_pct"] for d in formatted) / len(formatted), 1)
    trace = {
        "heading": "Pinecone Vector Retrieval",
        "text": (
            f"Found {len(formatted)} chunks from index '{target_index}' "
            f"(namespace='{target_ns}', top_k={top_k}, avg match: {avg_score}%)"
        ),
    }
    return formatted, trace


# Backwards-compatible alias so graph.py and existing tests continue working unchanged
search_chroma = search_pinecone


# ------------------------------------------    Testing Current File   -------------------------------------------
if __name__ == "__main__":
    print(f"Testing Pinecone index: '{PINECONE_INDEX_NAME}' (namespace='{PINECONE_NAMESPACE}')")
    print(f"Embedding model: '{EMBED_MODEL}'\n")

    test_query = "Explain HR leave policy?"
    try:
        hits, trace = search_pinecone(test_query, top_k=3)
        print(f"TRACE: {trace}\n")
        print(f"Found {len(hits)} result(s):\n")
        for i, h in enumerate(hits, start=1):
            print(f"[{i}] {h['score_pct']}% | {h['title']} (page {h['page']})")
            print(f"    {h['content'][:200].replace(chr(10), ' ')}...\n")
    except Exception as e:
        print(f"\nError: {e}")
