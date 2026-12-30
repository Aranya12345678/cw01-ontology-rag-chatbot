"""Document ingestion, cleaning, metadata extraction, and section-aware chunking."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS, CHUNKS_PATH, DATA_DIR, KB_DIR


def _extract_field(text: str, label: str, default: str = "") -> str:
    m = re.search(rf"\*\*{re.escape(label)}:\*\*\s*(.+)", text)
    return m.group(1).strip() if m else default


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown document by level-2/3 headings to preserve semantic boundaries."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    buf: list[str] = []

    for line in lines:
        if line.startswith("## ") or line.startswith("### "):
            body = "\n".join(buf).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = re.sub(r"^#+\s*", "", line).strip()
            buf = []
        else:
            buf.append(line)

    tail = "\n".join(buf).strip()
    if tail:
        sections.append((current_heading, tail))
    return sections


def _chunk_text(text: str, max_chars: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Chunk text while respecting paragraph/sentence boundaries where possible."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            # Prefer breaking on paragraph break, newline, or sentence end
            split_at = max(
                text.rfind("\n\n", start + max_chars // 2, end),
                text.rfind("\n", start + max_chars // 2, end),
                text.rfind(". ", start + max_chars // 2, end),
            )
            if split_at != -1:
                end = split_at + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def process_knowledge_base(
    kb_dir: Path = KB_DIR,
    chunk_size: int = CHUNK_SIZE_CHARS,
    chunk_overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[dict[str, Any]]:
    """Extract, clean, chunk, and attach structured metadata to all KB documents."""
    kb_path = Path(kb_dir)
    files = sorted(kb_path.glob("*.md")) + sorted(kb_path.glob("*.txt"))
    all_chunks: list[dict[str, Any]] = []
    global_idx = 0

    for fp in files:
        raw = fp.read_text(encoding="utf-8")
        cleaned = _clean_text(raw)

        # Document-level metadata
        title_match = re.search(r"^#\s+(.+)$", cleaned, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else fp.stem
        doc_id = _extract_field(cleaned, "Document ID", fp.stem.upper())
        category = _extract_field(cleaned, "Category", "General Support")
        version = _extract_field(cleaned, "Version", "1.0")
        owner = _extract_field(cleaned, "Owner", "Northbridge University")

        is_general_flag = "general guidance" in cleaned.lower()

        sections = _split_markdown_sections(cleaned)
        doc_chunk_idx = 0
        for heading, body in sections:
            # Skip pure header metadata block if short
            if heading == "Overview" and len(body) < 180 and "**Document ID:**" in body:
                continue
            pieces = _chunk_text(body, max_chars=chunk_size, overlap=chunk_overlap)
            for piece in pieces:
                guidance_type = (
                    "general_guidance"
                    if "general guidance" in heading.lower()
                    else "institutional_policy"
                )
                enriched_text = f"[{title} | {doc_id} | Section: {heading}]\n{piece}"
                all_chunks.append({
                    "chunk_id": f"{doc_id}-C{doc_chunk_idx:02d}",
                    "global_index": global_idx,
                    "doc_id": doc_id,
                    "title": title,
                    "source_file": fp.name,
                    "category": category,
                    "section": heading,
                    "guidance_type": guidance_type,
                    "version": version,
                    "owner": owner,
                    "has_general_guidance": is_general_flag,
                    "text": enriched_text,
                    "raw_text": piece,
                    "char_count": len(piece),
                })
                doc_chunk_idx += 1
                global_idx += 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_chunks
