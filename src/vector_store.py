"""Persistent dense vector store backed by local Ollama embeddings (nomic-embed-text) and NumPy cosine similarity."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests

from src.config import (
    CHUNKS_PATH,
    DATA_DIR,
    INDEX_PATH,
    META_PATH,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
    OLLAMA_TIMEOUT_SEC,
    ONTOLOGY_BOOST_CAT,
    ONTOLOGY_BOOST_DOC,
    TOP_K_RETRIEVAL,
)


class OllamaEmbeddingError(RuntimeError):
    """Raised when Ollama embedding endpoint fails."""


def embed_texts(
    texts: list[str],
    model: str = OLLAMA_EMBED_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = OLLAMA_TIMEOUT_SEC,
) -> np.ndarray:
    """Compute L2-normalized dense embeddings via local Ollama /api/embed (with /api/embeddings fallback)."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    vectors: list[list[float]] = []
    embed_url = f"{base_url.rstrip('/')}/api/embed"
    legacy_url = f"{base_url.rstrip('/')}/api/embeddings"

    # Try modern batch /api/embed first
    try:
        resp = requests.post(embed_url, json={"model": model, "input": texts}, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            if "embeddings" in data and len(data["embeddings"]) == len(texts):
                vectors = data["embeddings"]
    except requests.RequestException as exc:
        raise OllamaEmbeddingError(f"Could not connect to Ollama at {base_url}: {exc}") from exc

    # Fallback to per-item /api/embeddings for older Ollama builds
    if not vectors:
        for text in texts:
            try:
                r = requests.post(legacy_url, json={"model": model, "prompt": text}, timeout=timeout)
                r.raise_for_status()
                vectors.append(r.json()["embedding"])
            except Exception as exc:  # noqa: BLE001
                raise OllamaEmbeddingError(f"Ollama embedding failed for model '{model}': {exc}") from exc

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class VectorStore:
    """Exact cosine-similarity vector store with ontology-aware metadata boosting."""

    def __init__(
        self,
        index_path: Path = INDEX_PATH,
        chunks_path: Path = CHUNKS_PATH,
        meta_path: Path = META_PATH,
    ) -> None:
        self.index_path = Path(index_path)
        self.chunks_path = Path(chunks_path)
        self.meta_path = Path(meta_path)
        self.embeddings: np.ndarray | None = None
        self.chunks: list[dict[str, Any]] = []
        self.metadata: dict[str, Any] = {}

    def is_built(self) -> bool:
        return self.index_path.exists() and self.chunks_path.exists()

    def build(self, chunks: list[dict[str, Any]], model: str = OLLAMA_EMBED_MODEL) -> dict[str, Any]:
        t0 = time.perf_counter()
        # Use official nomic-embed-text asymmetric task prefix for sharper retrieval separation
        prefix = "search_document: " if "nomic" in model.lower() else ""
        texts = [f"{prefix}{c['title']} — {c['section']}: {c['raw_text']}" for c in chunks]
        embeddings = embed_texts(texts, model=model)
        elapsed = time.perf_counter() - t0

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(self.index_path), embeddings=embeddings)
        self.chunks_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

        meta = {
            "embed_model": model,
            "num_chunks": len(chunks),
            "embedding_dim": int(embeddings.shape[1]) if embeddings.size else 0,
            "num_documents": len({c["doc_id"] for c in chunks}),
            "build_time_sec": round(elapsed, 3),
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "similarity_metric": "cosine (L2-normalised dot product)",
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        self.embeddings = embeddings
        self.chunks = chunks
        self.metadata = meta
        return meta

    def load(self) -> None:
        if not self.is_built():
            raise FileNotFoundError(
                f"Vector index not found at {self.index_path}. Run `python scripts/ingest.py` first."
            )
        data = np.load(str(self.index_path))
        self.embeddings = data["embeddings"].astype(np.float32)
        self.chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        if self.meta_path.exists():
            self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def search(
        self,
        query: str,
        top_k: int = TOP_K_RETRIEVAL,
        expansion_terms: list[str] | None = None,
        boost_source_files: list[str] | None = None,
        boost_categories: list[str] | None = None,
        model: str = OLLAMA_EMBED_MODEL,
    ) -> tuple[list[dict[str, Any]], str]:
        """Search vector index.

        When ontology parameters are supplied, performs ontology-enhanced retrieval:
        1. Appends ontology `queryExpansionTerms` to the embedding query.
        2. Applies bounded metadata boosts for ontology-recommended documents/categories.
        """
        if self.embeddings is None:
            self.load()
        assert self.embeddings is not None

        expanded_query = query.strip()
        if expansion_terms:
            expanded_query = f"{expanded_query} | Domain context: {' '.join(expansion_terms)}"

        prefix = "search_query: " if "nomic" in model.lower() else ""
        q_vec = embed_texts([f"{prefix}{expanded_query}"], model=model)[0]
        raw_sims = self.embeddings @ q_vec

        boost_files_set = set(boost_source_files or [])
        boost_cats_set = set(boost_categories or [])

        scored: list[dict[str, Any]] = []
        for idx, chunk in enumerate(self.chunks):
            base_score = float(raw_sims[idx])
            doc_boost = ONTOLOGY_BOOST_DOC if chunk["source_file"] in boost_files_set else 0.0
            cat_boost = ONTOLOGY_BOOST_CAT if chunk["category"] in boost_cats_set else 0.0
            total_boost = doc_boost + cat_boost
            final_score = base_score + total_boost
            entry = dict(chunk)
            entry["cosine_score"] = round(base_score, 4)
            entry["ontology_boost"] = round(total_boost, 4)
            entry["final_score"] = round(final_score, 4)
            scored.append(entry)

        scored.sort(key=lambda item: item["final_score"], reverse=True)
        return scored[:top_k], expanded_query
