"""
rag.py — RAG engine with epistemic intent detection and structured prompt construction
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import embeddings as Embeddings
from vectorstore import VectorStore, AnnotatedChunk
from llm import LLMClient


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class Intent:
    focus_type: Optional[str] = None      # 'definite' | 'speculative' | None
    section_hint: Optional[str] = None    # section name
    is_comparative: bool = False


@dataclass
class TagCounts:
    D: int = 0
    S: int = 0
    G: int = 0
    L: int = 0
    has_epistemic: bool = False


@dataclass
class RAGResult:
    response: str
    chunks: list[AnnotatedChunk]
    intent: Intent
    tag_counts: TagCounts


# ── Quick-query presets ───────────────────────────────────────────────────────

QUICK_QUERIES: list[dict] = [
    {"label": "Confident claims",      "icon": "✓", "query": "What are the main definite and confident claims in this paper?"},
    {"label": "Hedged statements",     "icon": "~", "query": "What speculative or hedged statements are made in the paper?"},
    {"label": "Research gaps",         "icon": "?", "query": "Summarise the research gaps identified in this paper."},
    {"label": "Limitations",           "icon": "!", "query": "What limitations does the paper acknowledge?"},
    {"label": "Methodology",           "icon": "⚙", "query": "Describe the methodology and approach used in this paper."},
    {"label": "Datasets & evaluation", "icon": "◉", "query": "What datasets were used and how were they evaluated?"},
    {"label": "Contribution",          "icon": "★", "query": "What is the novelty or primary contribution of this work?"},
    {"label": "Cross-paper compare",   "icon": "⇄", "query": "Compare the approaches and findings across all uploaded papers."},
]


# ── RAG engine ────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Orchestrates the full query pipeline:
    embed → intent detect → epistemic retrieval → LLM → parse tags
    """

    def __init__(self, store: VectorStore, llm: LLMClient):
        self._store = store
        self._llm = llm
        self._history: list[dict] = []   # [{'user': str, 'assistant': str}]

    def query(self, user_query: str) -> RAGResult:
        if self._store.chunk_count() == 0:
            raise RuntimeError("No documents in knowledge base. Upload a PDF first.")

        # 1. Embed query
        query_vec = Embeddings.embed(user_query)

        # 2. Detect intent
        intent = detect_intent(user_query)

        # 3. Epistemic retrieval (base)
        chunks = self._store.epistemic_retrieval(query_vec, k=7)

        # 4. Boost by intent focus type
        if intent.focus_type:
            boost = self._store.top_k(query_vec, 4, filter_={"epistemic_type": intent.focus_type})
            seen_ids = {c.id for c in chunks}
            for c in boost:
                if c.id not in seen_ids:
                    chunks.append(c)
                    seen_ids.add(c.id)

        # 5. Cap at 8 chunks
        chunks = chunks[:8]

        # 6. Build knowledge summary
        summary = self._store.build_knowledge_summary()

        # 7. Call LLM
        raw_response = self._llm.epistemic_chat(
            query=user_query,
            chunks=chunks,
            summary=summary,
            history=self._history,
        )

        # 8. Parse tags
        tag_counts = parse_epistemic_tags(raw_response)

        # 9. Append to history (bounded to 10 turns)
        self._history.append({"user": user_query, "assistant": raw_response})
        if len(self._history) > 10:
            self._history.pop(0)

        return RAGResult(
            response=raw_response,
            chunks=chunks,
            intent=intent,
            tag_counts=tag_counts,
        )

    def clear_history(self) -> None:
        self._history = []

    def history_length(self) -> int:
        return len(self._history)


# ── Intent detection ──────────────────────────────────────────────────────────

def detect_intent(query: str) -> Intent:
    q = query.lower()
    intent = Intent()

    if re.search(r"confident|definite|certain|proves?|demonstrates?", q):
        intent.focus_type = "definite"
    if re.search(r"speculative|hedge|uncertain|might|may\b|suggests?", q):
        intent.focus_type = "speculative"
    if re.search(r"method|approach|architecture|framework", q):
        intent.section_hint = "Methods"
    if re.search(r"result|performance|accuracy|f1|metric", q):
        intent.section_hint = "Experiments"
    if re.search(r"\bgap|future\b|open question", q):
        intent.section_hint = "Conclusion"
    if re.search(r"limitation|drawback|weakness", q):
        intent.section_hint = "Discussion"
    if re.search(r"compare|versus|vs\.?|contrast", q):
        intent.is_comparative = True

    return intent


# ── Epistemic tag parser ──────────────────────────────────────────────────────

def parse_epistemic_tags(response: str) -> TagCounts:
    counts = TagCounts()
    for match in re.finditer(r"\[([DSGL])\]", response):
        tag = match.group(1)
        if tag == "D":
            counts.D += 1
        elif tag == "S":
            counts.S += 1
        elif tag == "G":
            counts.G += 1
        elif tag == "L":
            counts.L += 1

    counts.has_epistemic = (counts.D + counts.S + counts.G + counts.L) > 0
    return counts
