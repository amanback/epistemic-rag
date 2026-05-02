"""
pipeline.py — PDF ingestion + baseline hedge/stance detection
Based on BioScope lexicon (Vincze et al. 2008) and CoNLL-2010 framework (Farkas et al. 2010)
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pypdf


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class Page:
    page_num: int
    text: str


@dataclass
class Segment:
    section: str
    text: str


@dataclass
class Chunk:
    id: str
    text: str
    section: str
    doc_id: str
    doc_title: str
    word_start: int
    word_end: int


@dataclass
class SentenceAnalysis:
    sentence: str
    section: str
    stance: str          # 'definite' | 'speculative' | 'neutral'
    hedge_score: float
    definiteness_score: float
    hedge_matches: list[str]
    hedge_categories: dict[str, int]


@dataclass
class BaselineSummary:
    total: int
    definite_count: int
    speculative_count: int
    neutral_count: int
    definite_ratio: float
    speculative_ratio: float
    top_hedge_cues: list[dict]   # [{'cue': str, 'count': int}]


@dataclass
class BaselineResult:
    sentence_analyses: list[SentenceAnalysis]
    summary: BaselineSummary


@dataclass
class IngestedDoc:
    filename: str
    full_text: str
    pages: list[Page]
    segments: list[Segment]
    baseline_result: BaselineResult
    chunks: list[Chunk]


# ── Section detection patterns ────────────────────────────────────────────────

SECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("Abstract",      re.compile(r"^abstract$", re.I)),
    ("Introduction",  re.compile(r"^(\d+\.?\s*)?(introduction|background|motivation)$", re.I)),
    ("Related Work",  re.compile(r"^(\d+\.?\s*)?(related\s+work|literature\s+review)$", re.I)),
    ("Methods",       re.compile(r"^(\d+\.?\s*)?(method(ology)?|approach|model|framework)$", re.I)),
    ("Experiments",   re.compile(r"^(\d+\.?\s*)?(experiment(s)?|evaluation|results?)$", re.I)),
    ("Discussion",    re.compile(r"^(\d+\.?\s*)?(discussion|analysis|ablation)$", re.I)),
    ("Conclusion",    re.compile(r"^(\d+\.?\s*)?(conclusion(s)?|future\s+work)$", re.I)),
    ("References",    re.compile(r"^(references?|bibliography)$", re.I)),
]

# ── BioScope-derived hedge cue lexicon ────────────────────────────────────────

HEDGE_LEXICON: dict[str, list[str]] = {
    "modal_verbs":          ["may", "might", "could", "would", "should", "can"],
    "epistemic_adverbs":    ["possibly", "probably", "perhaps", "apparently", "seemingly",
                             "presumably", "likely", "unlikely", "reportedly"],
    "epistemic_adjectives": ["possible", "probable", "uncertain", "unclear", "unknown",
                             "hypothetical", "potential", "tentative", "approximate"],
    "cognitive_verbs":      ["suggest", "indicate", "appear", "seem", "believe", "assume",
                             "propose", "hypothesize", "speculate", "think", "expect",
                             "suppose", "conjecture", "estimate"],
    "approximators":        ["about", "around", "approximately", "roughly", "nearly",
                             "almost", "somewhat", "rather", "fairly"],
    "future_phrases":       ["future work", "future research", "will be", "can be extended",
                             "remains to be", "yet to be", "needs further"],
    "limitation_phrases":   ["however", "although", "despite", "limitation", "drawback",
                             "challenge", "difficult", "not always", "does not"],
}

ALL_HEDGE_CUES: list[str] = [cue for cues in HEDGE_LEXICON.values() for cue in cues]

DEFINITE_CUES: list[str] = [
    "show", "demonstrate", "prove", "confirm", "establish", "achieve", "outperform",
    "significantly", "clearly", "result in", "we find", "we found", "we show",
    "we demonstrate", "our method", "our approach",
]

# ── Main ingestion entry point ────────────────────────────────────────────────

def ingest_document(pdf_path: str | Path) -> IngestedDoc:
    """Read a PDF, segment it, run baseline analysis, and produce chunks."""
    path = Path(pdf_path)
    full_text, pages = _read_pdf(path)
    segments = segment_document(full_text)
    baseline_result = baseline_analyse(segments)
    chunks = chunk_for_embedding(segments, doc_id=path.name, doc_title=path.stem)

    return IngestedDoc(
        filename=path.name,
        full_text=full_text,
        pages=pages,
        segments=segments,
        baseline_result=baseline_result,
        chunks=chunks,
    )


def _read_pdf(path: Path) -> tuple[str, list[Page]]:
    """Extract text from all pages using pypdf."""
    reader = pypdf.PdfReader(str(path))
    pages: list[Page] = []
    full_text_parts: list[str] = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(Page(page_num=i, text=text))
        full_text_parts.append(text)

    return "\n".join(full_text_parts), pages


# ── Segmentation ─────────────────────────────────────────────────────────────

def segment_document(full_text: str) -> list[Segment]:
    """Split document into logical sections using header detection."""
    lines = re.split(r"\n+", full_text)
    segments: list[Segment] = []
    current_section = "Preamble"
    current_lines: list[str] = []

    for line in lines:
        trimmed = line.strip()
        if not trimmed:
            continue

        matched_name = _match_section(trimmed)
        if matched_name:
            if current_lines:
                segments.append(Segment(section=current_section,
                                        text=" ".join(current_lines).strip()))
                current_lines = []
            current_section = matched_name
        else:
            current_lines.append(trimmed)

    if current_lines:
        segments.append(Segment(section=current_section,
                                text=" ".join(current_lines).strip()))

    return segments


def _match_section(line: str) -> Optional[str]:
    for name, pattern in SECTION_PATTERNS:
        if pattern.match(line.strip()):
            return name
    return None


# ── Baseline hedge/stance detection ──────────────────────────────────────────

def baseline_analyse(segments: list[Segment]) -> BaselineResult:
    """Run BioScope-derived hedge detection over all non-reference segments."""
    sentence_analyses: list[SentenceAnalysis] = []

    for seg in segments:
        if seg.section == "References":
            continue
        sentences = _split_sentences(seg.text)
        for sent in sentences:
            if sent.strip():
                sentence_analyses.append(analyse_sentence(sent.strip(), seg.section))

    total = len(sentence_analyses)
    definite_count = sum(1 for s in sentence_analyses if s.stance == "definite")
    speculative_count = sum(1 for s in sentence_analyses if s.stance == "speculative")
    neutral_count = total - definite_count - speculative_count

    # Collect top hedge cues by frequency
    cue_freq: dict[str, int] = {}
    for sa in sentence_analyses:
        for cue in sa.hedge_matches:
            cue_freq[cue] = cue_freq.get(cue, 0) + 1

    top_hedge_cues = sorted(
        [{"cue": cue, "count": count} for cue, count in cue_freq.items()],
        key=lambda x: x["count"],
        reverse=True,
    )[:10]

    summary = BaselineSummary(
        total=total,
        definite_count=definite_count,
        speculative_count=speculative_count,
        neutral_count=neutral_count,
        definite_ratio=definite_count / total if total > 0 else 0.0,
        speculative_ratio=speculative_count / total if total > 0 else 0.0,
        top_hedge_cues=top_hedge_cues,
    )

    return BaselineResult(sentence_analyses=sentence_analyses, summary=summary)


def analyse_sentence(sentence: str, section: str) -> SentenceAnalysis:
    """Analyse a single sentence for epistemic stance."""
    lower = sentence.lower()
    hedge_matches: list[str] = []
    hedge_categories: dict[str, int] = {}

    for category, cues in HEDGE_LEXICON.items():
        for cue in cues:
            if cue in lower:
                hedge_matches.append(cue)
                hedge_categories[category] = hedge_categories.get(category, 0) + 1

    definitive_matches = [cue for cue in DEFINITE_CUES if cue in lower]

    hedge_score = min(len(hedge_matches) / 3, 1.0)
    definiteness_score = min(len(definitive_matches) / 2, 1.0)

    if hedge_score > 0.3 and hedge_score >= definiteness_score:
        stance = "speculative"
    elif definiteness_score > 0.2 and definiteness_score > hedge_score:
        stance = "definite"
    else:
        stance = "neutral"

    return SentenceAnalysis(
        sentence=sentence,
        section=section,
        stance=stance,
        hedge_score=hedge_score,
        definiteness_score=definiteness_score,
        hedge_matches=hedge_matches,
        hedge_categories=hedge_categories,
    )


def _split_sentences(text: str) -> list[str]:
    """Naive sentence splitter on .!? boundaries."""
    return re.findall(r"[^.!?]+[.!?]+", text) or [text]


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_for_embedding(
    segments: list[Segment],
    doc_id: str,
    doc_title: str,
    window: int = 200,
    overlap: int = 40,
) -> list[Chunk]:
    """Produce overlapping word-window chunks from all non-reference segments."""
    chunks: list[Chunk] = []

    for seg in segments:
        if seg.section == "References":
            continue

        words = seg.text.split()
        if not words:
            continue

        if len(words) <= window:
            chunks.append(Chunk(
                id=f"{doc_id}__{seg.section}__0",
                text=seg.text,
                section=seg.section,
                doc_id=doc_id,
                doc_title=doc_title,
                word_start=0,
                word_end=len(words),
            ))
        else:
            start = 0
            idx = 0
            while start < len(words):
                end = min(start + window, len(words))
                text = " ".join(words[start:end])
                chunks.append(Chunk(
                    id=f"{doc_id}__{seg.section}__{idx}",
                    text=text,
                    section=seg.section,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    word_start=start,
                    word_end=end,
                ))
                if end >= len(words):
                    break       # reached end of segment — don't loop back
                start = end - overlap
                idx += 1

    return chunks
