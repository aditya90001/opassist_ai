# ingest.py
import hashlib
from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from vector_db import embeddings, get_collection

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
        if "page" not in doc.metadata:
            doc.metadata["page"] = 1  # TXT and DOCX don't have pages
        else:
            doc.metadata["page"] = doc.metadata["page"] + 1  # 1-based page number
    return docs


def _stable_chunk_id(source: str, page: int, chunk_index: int, content: str) -> str:
    """Generate a deterministic ID for idempotent upserts."""
    raw = f"{source}::page={page}::idx={chunk_index}::{content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def ingest_documents(target_path: str, chunk_size: int = 800, chunk_overlap: int = 150) -> dict:
    path = Path(target_path)
    files = [path] if path.is_file() else [
        p for p in path.rglob("*") if p.suffix.lower() in LOADERS
    ]

    all_docs = []
    for f in files:
        all_docs.extend(load_file(str(f)))

    if not all_docs:
        print("No supported files (.pdf, .txt, .docx) found.")
        return {"files_processed": 0, "chunks_ingested": 0}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(all_docs)

    texts = [chunk.page_content for chunk in chunks]
    metadatas = []
    ids = []
    for idx, chunk in enumerate(chunks):
        source = str(chunk.metadata.get("source", "Internal Document"))
        page = int(chunk.metadata.get("page", 1))
        meta = {
            "source": source,
            "page": page,
            "chunk_index": idx,
        }
        metadatas.append(meta)
        ids.append(_stable_chunk_id(source, page, idx, chunk.page_content))

    vectors = embeddings.embed_documents(texts)
    collection = get_collection()
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas,
    )

    print(f"\nDone! Upserted {len(chunks)} chunks from {len(files)} file(s) into ChromaDB.")
    return {"files_processed": len(files), "chunks_ingested": len(chunks)}


# ------------------------------------------    Testing Current File   -------------------------------------------
if __name__ == "__main__":
    # Pass either a single file or a folder path
    ingest_documents(r"backend\data")
