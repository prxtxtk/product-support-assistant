"""BM25 + bigram + generalized error-code boosting RAG retriever with exact citation tracking."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.models import DocumentChunk, RetrievedPassage
from src.rag.ingest import load_documents_from_dir

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "has", "have", "how", "i", "if", "in", "into", "is", "it",
    "its", "me", "my", "no", "not", "of", "on", "or", "our", "please", "should",
    "so", "that", "the", "their", "them", "there", "these", "they", "this", "to",
    "up", "use", "using", "was", "we", "what", "when", "where", "which", "why",
    "will", "with", "you", "your",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")
GENERAL_CODE_RE = re.compile(r"\b[a-z]{1,3}\d{2,4}\b", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def make_bigrams(tokens: List[str]) -> List[str]:
    return [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]


class SupportKnowledgeBase:
    """In-memory and JSON-serializable BM25 RAG index over product support documents."""

    def __init__(self, chunks: Optional[List[DocumentChunk]] = None, k1: float = 1.5, b: float = 0.75):
        self.chunks: List[DocumentChunk] = list(chunks) if chunks else []
        self.k1 = k1
        self.b = b
        self.idf: Dict[str, float] = {}
        self.term_freqs: List[Counter[str]] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_len: float = 1.0
        if self.chunks:
            self._build_index()

    @classmethod
    def from_directory(cls, docs_dir: str | Path) -> "SupportKnowledgeBase":
        chunks = load_documents_from_dir(docs_dir)
        return cls(chunks)

    def add_chunks(self, new_chunks: List[DocumentChunk]) -> None:
        """Append new chunks (e.g., from live Streamlit file upload) and rebuild the BM25 index."""
        self.chunks.extend(new_chunks)
        self._build_index()

    def _build_index(self) -> None:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return

        doc_freq: Counter[str] = Counter()
        self.term_freqs = []
        self.doc_lengths = []

        for ch in self.chunks:
            # Weight section headings 2x and include bigrams for phrase fidelity
            sec_tokens = tokenize(ch.section)
            body_tokens = tokenize(ch.text)
            all_terms = sec_tokens + sec_tokens + body_tokens + make_bigrams(sec_tokens + body_tokens)
            tf = Counter(all_terms)
            self.term_freqs.append(tf)
            self.doc_lengths.append(max(1, len(body_tokens)))
            for term in tf:
                doc_freq[term] += 1

        self.avg_doc_len = sum(self.doc_lengths) / n_docs
        self.idf = {
            term: math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            for term, df in doc_freq.items()
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        doc_types: Optional[Sequence[str]] = None,
        min_score: float = 0.12,
    ) -> List[RetrievedPassage]:
        """Retrieve top-k passages using normalized BM25 + generalized error-code boosting."""
        if not self.chunks:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        q_terms = q_tokens + make_bigrams(q_tokens)
        q_codes = {m.lower() for m in GENERAL_CODE_RE.findall(query)}
        allowed_types = set(doc_types) if doc_types else None

        # Compute theoretical max BM25 for query to normalize scores cleanly into [0, 1]
        max_possible = sum(self.idf.get(t, 0.0) * (self.k1 + 1.0) for t in set(q_terms)) or 1.0

        scored: List[RetrievedPassage] = []
        for idx, chunk in enumerate(self.chunks):
            if allowed_types and chunk.doc_type not in allowed_types:
                continue

            tf = self.term_freqs[idx]
            dl = self.doc_lengths[idx]
            raw_bm25 = 0.0
            for term in set(q_terms):
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_doc_len))
                raw_bm25 += idf * ((freq * (self.k1 + 1.0)) / denom)

            norm_score = min(1.0, (raw_bm25 / max_possible) * 2.2)

            # Generalized error/bulletin code boost (section title match boosted stronger than table mention)
            sec_lower = chunk.section.lower()
            txt_lower = chunk.text.lower()
            for code in q_codes:
                if code in sec_lower:
                    norm_score = min(1.0, norm_score + 0.28)
                elif code in txt_lower:
                    norm_score = min(1.0, norm_score + 0.12)

            if norm_score >= min_score:
                scored.append(RetrievedPassage(chunk=chunk, score=norm_score))

        scored.sort(key=lambda p: p.score, reverse=True)
        return scored[:top_k]

    def save_index(self, index_path: str | Path) -> None:
        path = Path(index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [c.to_dict() for c in self.chunks]}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_index(cls, index_path: str | Path) -> "SupportKnowledgeBase":
        data = json.loads(Path(index_path).read_text(encoding="utf-8"))
        chunks = [
            DocumentChunk(
                chunk_id=item["chunk_id"],
                doc_name=item["doc_name"],
                doc_type=item["doc_type"],
                page=item["page"],
                section=item["section"],
                text=item["text"],
            )
            for item in data.get("chunks", [])
        ]
        return cls(chunks)

    def stats(self) -> Dict[str, int]:
        by_doc: Dict[str, int] = Counter(c.doc_name for c in self.chunks)
        return {"total_chunks": len(self.chunks), "documents": len(by_doc), **by_doc}
