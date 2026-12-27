import threading
from typing import Any

from config import (
    EMBED_MODEL,
    PINECONE_API_KEY,
    PINECONE_CLOUD,
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
    PINECONE_REGION,
    RAG_TOP_K,
)

EXPECTED_EMBED_DIM = 384


class SentenceTransformerEmbeddings:
    """Thread-safe lazy singleton wrapper around Sentence Transformers.

    Loads ``EMBED_MODEL`` (sentence-transformers/all-MiniLM-L6-v2) once per
    process and produces 384-dimensional L2-normalized vectors for both document
    ingestion and query encoding. Fails loudly if the model cannot be loaded or
    returns an unexpected dimension (no silent fallbacks).
    """

    def __init__(self, model_name: str = EMBED_MODEL, expected_dim: int = EXPECTED_EMBED_DIM):
        self.model_name = model_name
        self.expected_dim = expected_dim
        self._model = None
        self._lock = threading.Lock()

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

    def embed_query(self, text: str) -> list[float]:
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


def get_index(index_name: str | None = None):
    """Return a cached Pinecone Index connection (never creates an index per request)."""
    global _pc_index, _pc_index_name
    target_index = index_name or PINECONE_INDEX_NAME
    if _pc_index is None or _pc_index_name != target_index:
        with _pc_lock:
            if _pc_index is None or _pc_index_name != target_index:
                pc = _get_pinecone_client()
                _pc_index = pc.Index(target_index)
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
        index = get_index(index_name=target_index)
        query_kwargs: dict[str, Any] = {
            "vector": query_embedding,
            "top_k": top_k,
            "include_metadata": True,
            "namespace": target_ns,
        }
        if metadata_filter:
            query_kwargs["filter"] = metadata_filter
        results = index.query(**query_kwargs)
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
