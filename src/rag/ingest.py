"""Document ingestion and section-aware chunking for PDF, Markdown, and TXT files.

Supports generic documents:
- Preserves leading text before the first section header on any page.
- Detects `Section X.Y: ...`, Markdown `#` headings, and numbered headings.
- Applies sliding-window sub-chunking for long sections so retrieval stays focused.
"""
from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader

from src.models import DocumentChunk

# Match explicit "Section X.Y: Title", Markdown headings "# Title", or numbered headings "1.2 Title"
SECTION_PATTERN = re.compile(
    r"(?:^|\n)\s*((?:Section\s+\d+(?:\.\d+)?\s*:\s*[^\n]+)|(?:#{1,3}\s+[^\n]+))",
    re.IGNORECASE,
)
GENERIC_FOOTER_RE = re.compile(r"[^\n|]{3,80}\|\s*Page\s+\d+\s*$", re.IGNORECASE | re.MULTILINE)

MAX_CHUNK_CHARS = 900
CHUNK_OVERLAP = 120


def infer_doc_type(filename: str) -> str:
    lower = filename.lower()
    if "bulletin" in lower or "addendum" in lower or "notice" in lower:
        return "bulletin"
    if "warranty" in lower or "policy" in lower:
        return "warranty"
    if "faq" in lower:
        return "faq"
    if "manual" in lower or "guide" in lower:
        return "manual"
    return "other"


def _clean_text(text: str) -> str:
    cleaned = GENERIC_FOOTER_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _subchunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    parts: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        # Try to break at a sentence boundary
        if end < len(text):
            period_idx = text.rfind(". ", start + max_chars // 2, end)
            if period_idx != -1:
                end = period_idx + 1
        chunk = text[start:end].strip()
        if chunk:
            parts.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return parts


def _split_page_by_sections(
    page_text: str,
    doc_name: str,
    doc_type: str,
    page_num: int,
    start_idx: int,
) -> List[DocumentChunk]:
    """Split a page's text into section-aware chunks while retaining any pre-header text."""
    raw = GENERIC_FOOTER_RE.sub("", page_text).strip()
    if not raw:
        return []

    matches = list(SECTION_PATTERN.finditer(raw))
    sections: List[Tuple[str, str]] = []

    if not matches:
        sections.append(("General Information", _clean_text(raw)))
    else:
        # Preserve any leading content before the first heading (e.g., page continuations or intros)
        leading = _clean_text(raw[: matches[0].start()])
        if len(leading) >= 40:
            sections.append(("Page Introduction / Continuation", leading))

        for i, match in enumerate(matches):
            raw_title = match.group(1).strip().lstrip("#").strip()
            sec_title = re.sub(r"\s+", " ", raw_title)
            sec_start = match.start()
            sec_end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
            body = _clean_text(raw[sec_start:sec_end])
            if len(body) >= 25:
                sections.append((sec_title, body))

    chunks: List[DocumentChunk] = []
    stem = Path(doc_name).stem
    for sec_title, body in sections:
        subchunks = _subchunk_text(body)
        for sub_idx, piece in enumerate(subchunks):
            title_label = sec_title if len(subchunks) == 1 else f"{sec_title} (Part {sub_idx + 1})"
            chunks.append(DocumentChunk(
                chunk_id=f"{stem}_p{page_num}_c{start_idx + len(chunks)}",
                doc_name=doc_name,
                doc_type=doc_type,
                page=page_num,
                section=title_label,
                text=piece,
            ))

    return chunks


def load_pdf_bytes(data: bytes, filename: str) -> List[DocumentChunk]:
    """Extract section-aware chunks from uploaded PDF bytes."""
    reader = PdfReader(io.BytesIO(data))
    doc_type = infer_doc_type(filename)
    all_chunks: List[DocumentChunk] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        all_chunks.extend(
            _split_page_by_sections(raw_text, filename, doc_type, page_idx, len(all_chunks))
        )
    return all_chunks


def load_text_bytes(data: bytes, filename: str) -> List[DocumentChunk]:
    """Extract section-aware chunks from uploaded Markdown or plain text bytes."""
    raw_text = data.decode("utf-8", errors="ignore")
    doc_type = infer_doc_type(filename)
    return _split_page_by_sections(raw_text, filename, doc_type, 1, 0)


def load_pdf_document(filepath: Path) -> List[DocumentChunk]:
    return load_pdf_bytes(filepath.read_bytes(), filepath.name)


def load_text_document(filepath: Path) -> List[DocumentChunk]:
    return load_text_bytes(filepath.read_bytes(), filepath.name)


def load_documents_from_dir(docs_dir: str | os.PathLike) -> List[DocumentChunk]:
    """Load and chunk all supported documents (.pdf, .md, .txt) from a directory."""
    directory = Path(docs_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Documents directory not found: {directory}")

    chunks: List[DocumentChunk] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            chunks.extend(load_pdf_document(path))
        elif suffix in {".md", ".txt"}:
            chunks.extend(load_text_document(path))
    return chunks
