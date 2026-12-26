import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from config import CHROMA_PATH, CHROMA_COLLECTION_NAME, EMBED_MODEL, RAG_TOP_K


class _LightweightONNXEmbeddings:
    """Lazy wrapper around ChromaDB's built-in ONNX all-MiniLM-L6-v2 model.
    Avoids loading PyTorch / sentence-transformers so the app fits in 512 MB RAM.
    """

    def __init__(self):
        self._ef = None

    def _get_ef(self):
        if self._ef is None:
            self._ef = DefaultEmbeddingFunction()
        return self._ef

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in self._get_ef()([text])[0]]

    def embed_documents(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
        if not texts:
            return []
        ef = self._get_ef()
        results: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            results.extend([[float(x) for x in vec] for vec in ef(batch)])
        return results


embeddings = _LightweightONNXEmbeddings()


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
