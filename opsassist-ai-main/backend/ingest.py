# ingest.py
import argparse
import hashlib
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import PINECONE_INDEX_NAME, PINECONE_NAMESPACE
from vector_db import embeddings, ensure_index_exists, get_index

LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": lambda path: TextLoader(path, encoding="utf-8"),
    ".docx": Docx2txtLoader,
}


def load_file(file_path: str):
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type: {ext} (use .pdf, .txt, or .docx)")

    docs = LOADERS[ext](str(path)).load()

    # Ensure consistent metadata for citations
    for doc in docs:
        doc.metadata["source"] = path.name
        doc.metadata["document_type"] = ext.lstrip(".")
        if "page" not in doc.metadata:
            doc.metadata["page"] = 1  # TXT and DOCX don't have pages
        else:
            doc.metadata["page"] = doc.metadata["page"] + 1  # 1-based page number
    return docs


def _stable_chunk_id(source: str, page: int, chunk_index: int, content: str) -> str:
    """Generate a deterministic ID for idempotent Pinecone upserts."""
    raw = f"{source}::page={page}::idx={chunk_index}::{content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def ingest_documents(
    target_path: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    index_name: Optional[str] = None,
    namespace: Optional[str] = None,
    category: Optional[str] = None,
    embed_batch_size: int = 32,
    upsert_batch_size: int = 100,
) -> dict:
    """Load, chunk, embed (MiniLM-L6-v2, 384d, L2-normalized), and upsert into Pinecone."""
    target_index = index_name or PINECONE_INDEX_NAME
    target_ns = namespace if namespace is not None else PINECONE_NAMESPACE

    path = Path(target_path)
    files = [path] if path.is_file() else [
        p for p in path.rglob("*") if p.suffix.lower() in LOADERS
    ]

    all_docs = []
    for f in files:
        all_docs.extend(load_file(str(f)))

    if not all_docs:
        print("No supported files (.pdf, .txt, .docx) found.")
        return {
            "files_processed": 0,
            "chunks_ingested": 0,
            "index": target_index,
            "namespace": target_ns,
        }

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(all_docs)

    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts, batch_size=embed_batch_size)

    records = []
    for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
        source = str(chunk.metadata.get("source", "Internal Document"))
        page = int(chunk.metadata.get("page", 1))
        document_type = str(chunk.metadata.get("document_type", Path(source).suffix.lstrip(".") or "unknown"))
        chunk_id = _stable_chunk_id(source, page, idx, chunk.page_content)

        meta = {
            "source": source,
            "page": page,
            "chunk_index": idx,
            "chunk_id": chunk_id,
            "document_type": document_type,
            "text": chunk.page_content,
        }
        if category:
            meta["category"] = category

        records.append({
            "id": chunk_id,
            "values": vector,
            "metadata": meta,
        })

    ensure_index_exists(index_name=target_index)
    index = get_index(index_name=target_index)

    for i in range(0, len(records), upsert_batch_size):
        batch = records[i : i + upsert_batch_size]
        index.upsert(vectors=batch, namespace=target_ns)

    print(
        f"\nDone! Upserted {len(records)} chunks from {len(files)} file(s) "
        f"into Pinecone index '{target_index}' (namespace='{target_ns}')."
    )
    return {
        "files_processed": len(files),
        "chunks_ingested": len(records),
        "index": target_index,
        "namespace": target_ns,
    }


# ------------------------------------------    CLI / Ingestion Entrypoint   -------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into Pinecone serverless.")
    parser.add_argument(
        "--path",
        default=str(Path(__file__).resolve().parent / "data"),
        help="File or directory path containing .pdf, .txt, or .docx documents.",
    )
    parser.add_argument("--index", default=None, help="Target Pinecone index name.")
    parser.add_argument("--namespace", default=None, help="Target Pinecone namespace.")
    parser.add_argument("--category", default=None, help="Optional metadata category tag.")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--embed-batch-size", type=int, default=32)
    parser.add_argument("--upsert-batch-size", type=int, default=100)
    args = parser.parse_args()

    ingest_documents(
        args.path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        index_name=args.index,
        namespace=args.namespace,
        category=args.category,
        embed_batch_size=args.embed_batch_size,
        upsert_batch_size=args.upsert_batch_size,
    )
