import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from config import CHROMA_PATH, CHROMA_COLLECTION_NAME, EMBED_MODEL, RAG_TOP_K

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)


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
