"""
vectorstore.py — In-memory numpy vector store
Implements: top_k, MMR (Maximal Marginal Relevance), epistemic_retrieval
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import embeddings as Embeddings


# ── Annotated chunk (Chunk + epistemic annotations + vector) ──────────────────

@dataclass
class AnnotatedChunk:
    id: str
    text: str
    section: str
    doc_id: str
    doc_title: str
    word_start: int
    word_end: int
    epistemic_type: str      # 'definite' | 'speculative' | 'neutral'
    hedge_score: float
    definiteness_score: float
    vector: np.ndarray
    score: float = 0.0       # cosine similarity (set at retrieval time)
    mmr_score: float = 0.0   # MMR score (set at retrieval time)


# ── In-memory vector store ────────────────────────────────────────────────────

class VectorStore:
    def __init__(self):
        self._chunks: list[AnnotatedChunk] = []
        self._matrix: Optional[np.ndarray] = None   # (N, D) float32
        self._doc_meta: dict[str, dict] = {}         # doc_id → ExtractionResult dict

    # ── Mutation ──────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[AnnotatedChunk]) -> None:
        """Add annotated chunks and (re)build the vector matrix."""
        self._chunks.extend(chunks)
        all_vecs = [c.vector for c in self._chunks]
        self._matrix = np.stack(all_vecs, axis=0).astype(np.float32)  # (N, D)

    def add_doc_meta(self, doc_id: str, extraction: dict) -> None:
        self._doc_meta[doc_id] = extraction

    def clear(self) -> None:
        self._chunks = []
        self._matrix = None
        self._doc_meta = {}

    # ── Accessors ─────────────────────────────────────────────────────────────

    def chunk_count(self) -> int:
        return len(self._chunks)

    def doc_count(self) -> int:
        return len(self._doc_meta)

    def get_doc_meta(self, doc_id: str) -> Optional[dict]:
        return self._doc_meta.get(doc_id)

    def get_all_doc_meta(self) -> dict:
        return self._doc_meta

    def get_stats(self) -> dict:
        by_type = {"definite": 0, "speculative": 0, "neutral": 0}
        by_section: dict[str, int] = {}
        for c in self._chunks:
            by_type[c.epistemic_type] = by_type.get(c.epistemic_type, 0) + 1
            by_section[c.section] = by_section.get(c.section, 0) + 1
        return {
            "total_chunks": len(self._chunks),
            "by_type": by_type,
            "by_section": by_section,
            "doc_count": len(self._doc_meta),
        }

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _score_all(self, query_vec: np.ndarray, filter_: dict) -> list[tuple[float, AnnotatedChunk]]:
        """Compute cosine similarity for all chunks matching the filter."""
        if not self._chunks:
            return []

        # Apply filter
        indices = [
            i for i, c in enumerate(self._chunks)
            if (not filter_.get("epistemic_type") or c.epistemic_type == filter_["epistemic_type"])
            and (not filter_.get("section") or c.section == filter_["section"])
            and (not filter_.get("doc_id") or c.doc_id == filter_["doc_id"])
        ]

        if not indices:
            return []

        sub_matrix = self._matrix[indices]           # (M, D)
        q = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        scores = sub_matrix @ q                      # (M,) — valid since all-MiniLM normalizes

        return [(float(scores[j]), self._chunks[indices[j]]) for j in range(len(indices))]

    def top_k(
        self,
        query_vec: np.ndarray,
        k: int,
        filter_: Optional[dict] = None,
    ) -> list[AnnotatedChunk]:
        """Pure cosine similarity top-K retrieval with optional filter."""
        filter_ = filter_ or {}
        scored = self._score_all(query_vec, filter_)
        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, chunk in scored[:k]:
            c = AnnotatedChunk(**{**chunk.__dict__, "score": score})
            results.append(c)
        return results

    def mmr(
        self,
        query_vec: np.ndarray,
        k: int,
        lambda_: float = 0.65,
        candidate_k: int = 20,
    ) -> list[AnnotatedChunk]:
        """
        Maximal Marginal Relevance retrieval.
        λ=1 → pure similarity, λ=0 → pure diversity
        """
        scored = self._score_all(query_vec, {})
        scored.sort(key=lambda x: x[0], reverse=True)
        candidates = [
            AnnotatedChunk(**{**c.__dict__, "score": s})
            for s, c in scored[:candidate_k]
        ]

        selected: list[AnnotatedChunk] = []
        remaining = list(candidates)

        while len(selected) < k and remaining:
            best_idx = 0
            best_mmr = -float("inf")

            for i, cand in enumerate(remaining):
                relevance = cand.score
                if selected:
                    sims_to_selected = [
                        Embeddings.cosine_similarity(cand.vector, sel.vector)
                        for sel in selected
                    ]
                    max_sim = max(sims_to_selected)
                else:
                    max_sim = 0.0

                mmr_score = lambda_ * relevance - (1 - lambda_) * max_sim
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = i

            chosen = remaining.pop(best_idx)
            chosen.mmr_score = best_mmr
            selected.append(chosen)

        return selected

    def epistemic_retrieval(
        self,
        query_vec: np.ndarray,
        k: int = 7,
    ) -> list[AnnotatedChunk]:
        """
        Fusion retrieval:
          60% MMR general + top-2 definite channel + top-2 speculative channel
        Then deduplicate and re-rank by score.
        """
        general_k = max(1, int(k * 0.6))
        general = self.mmr(query_vec, general_k, lambda_=0.65, candidate_k=30)
        definite_boost = self.top_k(query_vec, 2, filter_={"epistemic_type": "definite"})
        speculative_boost = self.top_k(query_vec, 2, filter_={"epistemic_type": "speculative"})

        seen: set[str] = set()
        merged: list[AnnotatedChunk] = []
        for chunk in [*general, *definite_boost, *speculative_boost]:
            if chunk.id not in seen:
                seen.add(chunk.id)
                merged.append(chunk)

        merged.sort(key=lambda c: c.score, reverse=True)
        return merged[:k]

    # ── Knowledge summary for RAG prompt ──────────────────────────────────────

    def build_knowledge_summary(self) -> str:
        """Build a short text summary of all documents in the store."""
        if not self._doc_meta:
            return f"Knowledge base contains {len(self._chunks)} chunks from uploaded documents."

        lines = [f"DOCUMENTS IN KNOWLEDGE BASE ({len(self._doc_meta)}):"]
        for doc_id, meta in self._doc_meta.items():
            title = meta.get("title") or doc_id
            authors = ", ".join((meta.get("authors") or [])[:3])
            year = meta.get("year", "")
            summary = meta.get("summary", "")
            n_claims = len(meta.get("claims", []))
            n_gaps = len(meta.get("gaps", []))
            n_lims = len(meta.get("limitations", []))
            lines.append(
                f'• "{title}" ({authors}, {year}): {summary} '
                f"[{n_claims} claims, {n_gaps} gaps, {n_lims} limitations]"
            )

        return "\n".join(lines)
