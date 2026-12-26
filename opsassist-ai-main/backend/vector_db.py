import hashlib
import math
import os
import re
import chromadb
from config import CHROMA_PATH, CHROMA_COLLECTION_NAME, EMBED_MODEL, RAG_TOP_K

_EMBED_DIM = 384
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _hashed_embed(text: str, dim: int = _EMBED_DIM) -> list[float]:
    """Tiny pure-Python 384-dim L2-normalized hashing embedding (zero ML RAM)."""
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class _LowMemoryEmbeddings:
    """Uses a hosted embedding API (Gemini via LiteLLM) when GOOGLE_API_KEY is set,
    otherwise falls back to a tiny pure-Python hashing embedding so the app stays
    well under Render's 512 MB free-tier RAM limit (no PyTorch or ONNX runtime).
    """

    def _use_gemini(self) -> bool:
        return bool(os.getenv("GOOGLE_API_KEY"))

    def embed_query(self, text: str) -> list[float]:
        if self._use_gemini():
            try:
                import litellm
                resp = litellm.embedding(model="gemini/text-embedding-004", input=[text])
                return [float(x) for x in resp["data"][0]["embedding"]]
            except Exception as exc:
                print(f"[embeddings] Gemini embedding failed ({exc}); using low-memory fallback")
        return _hashed_embed(text)

    def embed_documents(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []
        if self._use_gemini():
            try:
                import litellm
                out: list[list[float]] = []
                for i in range(0, len(texts), batch_size):
                    resp = litellm.embedding(
                        model="gemini/text-embedding-004",
                        input=texts[i : i + batch_size],
                    )
                    out.extend([[float(x) for x in item["embedding"]] for item in resp["data"]])
                return out
            except Exception as exc:
                print(f"[embeddings] Gemini embedding failed ({exc}); using low-memory fallback")
        return [_hashed_embed(t) for t in texts]


embeddings = _LowMemoryEmbeddings()


def get_collection() -> chromadb.Collection:
    """Return (or create) the persistent ChromaDB collection using cosine similarity."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def search_chroma(query: str, top_k: int = RAG_TOP_K) -> tuple[list[dict], dict]:
    """Retrieve top-k chunks from ChromaDB with cosine similarity percentage scores and trace."""
    collection = get_collection()
    total_docs = collection.count()

    if total_docs == 0 or top_k <= 0:
        trace = {
            "heading": "ChromaDB Vector Retrieval",
            "text": f"Found 0 chunks from collection '{CHROMA_COLLECTION_NAME}' (collection is empty)",
        }
        return [], trace

    n_results = min(top_k, total_docs)
    query_embedding = embeddings.embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    formatted = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        meta = meta or {}
        # ChromaDB cosine distance = 1 - cosine_similarity
        similarity = 1.0 - float(dist)
        pct = round(max(0.0, min(1.0, similarity)) * 100, 1)
        formatted.append({
            "source_type": "pinecone",  # Preserved for API/frontend compatibility
            "title": meta.get("source", "Internal Document"),
            "page": meta.get("page", "N/A"),
            "content": doc,
            "score_pct": pct,
        })

    avg_score = round(sum(d["score_pct"] for d in formatted) / len(formatted), 1) if formatted else 0.0
    trace = {
        "heading": "ChromaDB Vector Retrieval",
        "text": f"Found {len(formatted)} chunks from collection '{CHROMA_COLLECTION_NAME}' (top_k={top_k}, avg match: {avg_score}%)",
    }

    return formatted, trace


# Backwards-compatible alias
search_pinecone = search_chroma


# ------------------------------------------    Testing Current File   -------------------------------------------
if __name__ == "__main__":
    print(f"Testing ChromaDB collection: '{CHROMA_COLLECTION_NAME}' at '{CHROMA_PATH}'")
    print(f"Embedding model: '{EMBED_MODEL}'\n")

    test_query = "Explain HR leave policy?"
    k = 3
    try:
        hits, trace = search_chroma(test_query, top_k=k)
        print(f"TRACE: {trace}\n")
        print(f"\nFound {len(hits)} result(s):\n")
        for i, h in enumerate(hits, start=1):
            print(f"[{i}] {h['score_pct']}% | {h['title']} (page {h['page']})")
            print(f"    {h['content'][:200].replace(chr(10), ' ')}...\n")
    except Exception as e:
        print(f"\nError: {e}")
