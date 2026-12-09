import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import rag

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"


def ingest_custom_document(title: str, content: str) -> Dict[str, Any]:
    """
    Dynamically ingests custom policy or FAQ text into ChromaDB and saves to knowledge directory.
    Returns chunk count and ingestion status.
    """
    if not title or not content or not content.strip():
        raise ValueError("Document title and content cannot be empty.")

    # Ensure title has .txt extension
    clean_title = title.strip().replace(" ", "_").lower()
    if not clean_title.endswith(".txt"):
        clean_title += ".txt"

    # Save to disk for durability
    file_path = KNOWLEDGE_DIR / clean_title
    file_path.write_text(content.strip(), encoding="utf-8")

    # Chunk and index into ChromaDB
    doc = {"source": clean_title, "content": content.strip(), "text": content.strip()}
    chunks = rag.split_into_chunks([doc])

    if not chunks:
        return {"title": clean_title, "chunks_added": 0, "status": "empty"}

    client = rag.get_chroma_client()
    embedding_fn = rag.get_embedding_function()
    collection = client.get_or_create_collection(
        name=rag.COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    ids = [c["id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas
    )

    return {
        "title": clean_title,
        "chunks_added": len(chunks),
        "status": "success"
    }


def list_indexed_documents() -> List[Dict[str, Any]]:
    """Lists all knowledge base documents currently in the knowledge directory and ChromaDB."""
    docs = []
    if not KNOWLEDGE_DIR.exists():
        return docs

    client = rag.get_chroma_client()
    try:
        collection = client.get_collection(name=rag.COLLECTION_NAME)
        total_chunks = collection.count()
    except Exception:
        total_chunks = 0

    for f in sorted(KNOWLEDGE_DIR.glob("*.txt")):
        try:
            stat = f.stat()
            docs.append({
                "filename": f.name,
                "size_bytes": stat.st_size,
                "last_modified": stat.st_mtime
            })
        except Exception:
            pass

    return docs
