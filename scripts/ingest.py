"""CLI script to process knowledge base documents, generate Ollama embeddings, and persist the vector index."""
from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS, KB_DIR, OLLAMA_EMBED_MODEL
from src.document_processor import process_knowledge_base
from src.vector_store import VectorStore


def main() -> None:
    print(f"[1/2] Processing Markdown documents from: {KB_DIR}")
    print(f"      Chunk size: {CHUNK_SIZE_CHARS} chars | Overlap: {CHUNK_OVERLAP_CHARS} chars")
    chunks = process_knowledge_base(KB_DIR, CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS)
    doc_ids = sorted({c["doc_id"] for c in chunks})
    print(f"      Extracted {len(chunks)} chunks across {len(doc_ids)} documents: {', '.join(doc_ids)}")

    print(f"[2/2] Computing dense embeddings via local Ollama model '{OLLAMA_EMBED_MODEL}'...")
    store = VectorStore()
    meta = store.build(chunks, model=OLLAMA_EMBED_MODEL)
    print("      Vector index saved successfully!")
    for k, v in meta.items():
        print(f"        - {k}: {v}")


if __name__ == "__main__":
    main()
