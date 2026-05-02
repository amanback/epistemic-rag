"""
main.py — EpistemicRAG CLI entry point
Usage:
    python main.py --pdf paper.pdf [paper2.pdf ...] --token hf_xxx

    Or with env variable:
    export HF_TOKEN=hf_xxx
    python main.py --pdf paper.pdf
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

# Only stdlib + rich at module level — everything else deferred inside main()
# to prevent macOS OOM-killing the process before the pipeline starts.
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.rule import Rule
from rich.text import Text

console = Console()

# ── Epistemic tag colours ─────────────────────────────────────────────────────

TAG_STYLES = {
    "[D]": "bold green",
    "[S]": "bold magenta",
    "[G]": "bold blue",
    "[L]": "bold yellow",
}

TAG_LABELS = {
    "D": ("D", "bold green",   "Definite"),
    "S": ("S", "bold magenta", "Speculative"),
    "G": ("G", "bold blue",    "Gap"),
    "L": ("L", "bold yellow",  "Limitation"),
}


# ── Main entry point ──────────────────────────────────────────────────────────

def main():
    # Load environment variables from .env file (for API keys)
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="EpistemicRAG — Epistemic stance-aware RAG for scientific papers"
    )
    parser.add_argument(
        "--pdf", nargs="+", required=True, metavar="FILE",
        help="Path(s) to PDF files to analyse",
    )
    parser.add_argument(
        "--token", default=os.environ.get("GROQ_API_KEY", os.environ.get("HF_TOKEN", "")),
        help="Groq API key (free at console.groq.com) or set GROQ_API_KEY env var",
    )
    parser.add_argument(
        "--model", default="llama-3.3-70b-versatile",
        help="Groq model (default: llama-3.3-70b-versatile). Also: llama-3.1-8b-instant",
    )
    args = parser.parse_args()

    if not args.token:
        console.print("[bold red]Error:[/] No API key provided.\n"
                      "Get a FREE Groq key at: https://console.groq.com → API Keys\n"
                      "Then run: python main.py --pdf paper.pdf --token gsk_xxx\n"
                      "Or: export GROQ_API_KEY=gsk_xxx")
        sys.exit(1)

    # Validate PDFs exist
    pdf_paths = []
    for p in args.pdf:
        path = Path(p)
        if not path.exists():
            console.print(f"[bold red]Error:[/] File not found: {p}")
            sys.exit(1)
        if path.suffix.lower() != ".pdf":
            console.print(f"[bold red]Error:[/] Not a PDF file: {p}")
            sys.exit(1)
        pdf_paths.append(path)

    # Banner
    console.print()
    console.print(Panel.fit(
        "[bold cyan]EpistemicRAG[/] [dim]— Epistemic Stance-Aware Scientific Paper Analysis[/]\n"
        "[dim]BioScope hedge detection · MMR retrieval · Llama-3.3-70B via Groq (free)[/]",
        border_style="cyan",
    ))
    console.print()

    # Deferred heavy imports — loaded here after banner, not at module startup
    console.print("[dim]Loading modules...[/]", end="\r")
    global QUICK_QUERIES, parse_epistemic_tags, AnnotatedChunk
    import numpy as np  # noqa: F401
    from pipeline import ingest_document
    from vectorstore import VectorStore, AnnotatedChunk
    from llm import LLMClient
    from rag import RAGEngine, QUICK_QUERIES, parse_epistemic_tags
    import embeddings as Embeddings
    gc.collect()
    console.print("[dim]              [/]", end="\r")  # clear line

    # Initialise components
    store = VectorStore()
    llm = LLMClient(token=args.token, model=args.model)
    engine = RAGEngine(store=store, llm=llm)

    # Process each PDF
    for pdf_path in pdf_paths:
        console.print(Rule(f"[bold]Processing: {pdf_path.name}[/]", style="dim"))
        _run_pipeline(pdf_path, store, llm)
        console.print()

    # Print vector store stats
    stats = store.get_stats()
    _print_store_stats(stats)

    # Interactive chat REPL
    _chat_repl(engine)


# ── 5-step pipeline ───────────────────────────────────────────────────────────

def _run_pipeline(pdf_path: Path, store, llm) -> None:

    # ── STEP 1: PDF Ingestion ─────────────────────────────────────────────────
    from pipeline import ingest_document
    with _step("1/5", "PDF Ingestion") as step:
        doc = ingest_document(pdf_path)
        step.update(f"[green]✓[/] {len(doc.pages)} pages · "
                    f"{len(doc.segments)} sections · "
                    f"{len(doc.chunks)} chunks")
    gc.collect()

    # ── STEP 2: LLM Feature Extraction ───────────────────────────────────────
    with _step("2/5", "LLM Extraction (Qwen2.5-72B)") as step:
        extraction = llm.extract_from_text(doc.full_text, doc.filename)
        n_claims = len(extraction.get("claims", []))
        n_gaps = len(extraction.get("gaps", []))
        n_lims = len(extraction.get("limitations", []))
        step.update(f"[green]✓[/] {n_claims} claims · {n_gaps} gaps · {n_lims} limitations")

    # Store doc meta
    store.add_doc_meta(doc.filename, extraction)
    gc.collect()

    # ── STEP 3: Metadata Fusion ───────────────────────────────────────────────
    with _step("3/5", "Metadata Fusion") as step:
        annotated = _annotate_chunks(doc.chunks, doc.baseline_result, extraction)
        step.update(f"[green]✓[/] {len(annotated)} chunks annotated")
    gc.collect()

    # ── STEP 4: Embedding (loads PyTorch here for the first time) ─────────────
    import embeddings as Embeddings
    with _step("4/5", "Embedding (all-MiniLM-L6-v2)") as step:
        texts = [c["text"] for c in annotated]
        vectors = Embeddings.embed_batch(texts, batch_size=16, show_progress=False)
        step.update(f"[green]✓[/] {len(vectors)} vectors · dim={vectors.shape[1]}")

    # ── STEP 5: Store in vector DB ────────────────────────────────────────────
    from vectorstore import AnnotatedChunk
    with _step("5/5", "Building Vector Store") as step:
        final_chunks = [
            AnnotatedChunk(
                id=c["id"], text=c["text"], section=c["section"],
                doc_id=c["doc_id"], doc_title=c["doc_title"],
                word_start=c["word_start"], word_end=c["word_end"],
                epistemic_type=c["epistemic_type"],
                hedge_score=c["hedge_score"],
                definiteness_score=c["definiteness_score"],
                vector=vec,
            )
            for c, vec in zip(annotated, vectors)
        ]
        store.add_chunks(final_chunks)
        step.update(f"[green]✓[/] {store.chunk_count()} total vectors indexed")
    gc.collect()

    # Print extraction results
    _print_extraction(extraction, doc.baseline_result)


# ── Chunk annotation (fusion logic) ──────────────────────────────────────────

def _annotate_chunks(chunks, baseline, extraction: dict) -> list[dict]:
    """
    Fuse LLM claims with baseline stance per chunk.
    Priority: LLM claim match → baseline section average → neutral
    """
    claims = extraction.get("claims", [])
    # Build a quick section → average stance map from baseline
    section_stats: dict[str, dict] = {}
    for sa in baseline.sentence_analyses:
        s = sa.section
        if s not in section_stats:
            section_stats[s] = {"hedge": [], "def": []}
        section_stats[s]["hedge"].append(sa.hedge_score)
        section_stats[s]["def"].append(sa.definiteness_score)

    annotated = []
    for chunk in chunks:
        epistemic_type = "neutral"
        hedge_score = 0.0
        definiteness_score = 0.0

        # Try LLM claim match (first 60 chars of claim in chunk text)
        chunk_lower = chunk.text.lower()
        for claim in claims:
            snippet = claim.get("text", "")[:60].lower()
            if snippet and snippet in chunk_lower:
                epistemic_type = claim.get("type", "neutral")
                break

        # Fallback to baseline section average
        if epistemic_type == "neutral" and chunk.section in section_stats:
            ss = section_stats[chunk.section]
            avg_hedge = sum(ss["hedge"]) / len(ss["hedge"]) if ss["hedge"] else 0.0
            avg_def   = sum(ss["def"])   / len(ss["def"])   if ss["def"]   else 0.0
            hedge_score = avg_hedge
            definiteness_score = avg_def
            if avg_hedge > 0.2:
                epistemic_type = "speculative"
            elif avg_def > 0.15:
                epistemic_type = "definite"

        annotated.append({
            "id": chunk.id,
            "text": chunk.text,
            "section": chunk.section,
            "doc_id": chunk.doc_id,
            "doc_title": chunk.doc_title,
            "word_start": chunk.word_start,
            "word_end": chunk.word_end,
            "epistemic_type": epistemic_type,
            "hedge_score": hedge_score,
            "definiteness_score": definiteness_score,
        })

    return annotated


# ── Terminal rendering helpers ────────────────────────────────────────────────

class _step:
    """Context manager for a single pipeline step with status line."""

    def __init__(self, label: str, desc: str):
        self.label = label
        self.desc = desc
        self._status = ""

    def __enter__(self):
        console.print(f"  [dim][{self.label}][/] {self.desc}...", end=" ")
        return self

    def update(self, msg: str):
        self._status = msg

    def __exit__(self, *_):
        console.print(self._status)


def _print_extraction(extraction: dict, baseline) -> None:
    """Render extracted claims, gaps, limitations, and hedge stats."""
    console.print()

    # Paper header
    title = extraction.get("title", "Unknown title")
    authors = ", ".join(extraction.get("authors", [])[:3])
    year = extraction.get("year", "")
    console.print(Panel(
        f"[bold]{title}[/]\n[dim]{authors} · {year}[/]\n\n{extraction.get('summary', '')}",
        title="[cyan]Paper Overview[/]",
        border_style="cyan",
    ))

    # Claims
    claims = extraction.get("claims", [])
    if claims:
        t = Table(title="Claims", show_header=True, header_style="bold", expand=True)
        t.add_column("Type", width=12)
        t.add_column("Section", width=14)
        t.add_column("Claim")
        for c in claims:
            ctype = c.get("type", "neutral")
            style = "green" if ctype == "definite" else "magenta"
            tag = "[D]" if ctype == "definite" else "[S]"
            t.add_row(
                Text(f"{tag} {ctype}", style=style),
                c.get("section", "—"),
                c.get("text", ""),
            )
        console.print(t)

    # Gaps
    gaps = extraction.get("gaps", [])
    if gaps:
        t = Table(title="Research Gaps", show_header=True, header_style="bold", expand=True)
        t.add_column("Kind", width=10)
        t.add_column("Description")
        for g in gaps:
            t.add_row(
                Text(g.get("kind", ""), style="blue"),
                g.get("text", ""),
            )
        console.print(t)

    # Limitations
    lims = extraction.get("limitations", [])
    if lims:
        t = Table(title="Limitations", show_header=True, header_style="bold", expand=True)
        t.add_column("Section", width=14)
        t.add_column("Description")
        for lim in lims:
            t.add_row(
                Text(lim.get("section", ""), style="yellow"),
                lim.get("text", ""),
            )
        console.print(t)

    # Baseline hedge stats
    s = baseline.summary
    console.print(Panel(
        f"[dim]Total sentences:[/] {s.total}   "
        f"[green]Definite:[/] {s.definite_count} ({s.definite_ratio:.1%})   "
        f"[magenta]Speculative:[/] {s.speculative_count} ({s.speculative_ratio:.1%})   "
        f"[dim]Neutral:[/] {s.neutral_count}\n"
        f"[dim]Top hedge cues:[/] " + ", ".join(
            f"[italic]{h['cue']}[/] ({h['count']})" for h in s.top_hedge_cues[:6]
        ),
        title="[dim]Baseline Hedge Detection (BioScope)[/]",
        border_style="dim",
    ))


def _print_store_stats(stats: dict) -> None:
    console.print(Rule("[bold cyan]Knowledge Base Ready[/]", style="cyan"))
    bt = stats["by_type"]
    console.print(
        f"  Docs: [bold]{stats['doc_count']}[/]  "
        f"Chunks: [bold]{stats['total_chunks']}[/]  "
        f"[green]Definite: {bt.get('definite', 0)}[/]  "
        f"[magenta]Speculative: {bt.get('speculative', 0)}[/]  "
        f"[dim]Neutral: {bt.get('neutral', 0)}[/]"
    )
    console.print()


def _print_quick_query_menu() -> None:
    console.print(Panel(
        "\n".join(
            f"  [bold cyan]{i+1})[/] {q['icon']} {q['label']}"
            for i, q in enumerate(QUICK_QUERIES)
        ) + "\n\n  [dim]Type a number, a custom question, or 'quit' to exit.[/]",
        title="[bold]Quick Queries[/]",
        border_style="bright_black",
    ))


def _render_response(result) -> None:
    """Render RAG response with colour-coded epistemic tags."""
    response = result.response

    # Colour-code tags inline
    coloured = response
    for tag, style in TAG_STYLES.items():
        coloured = coloured.replace(tag, f"[{style}]{tag}[/{style}]")

    console.print()
    console.print(Panel(
        coloured,
        title="[bold cyan]EpistemicRAG[/]",
        border_style="cyan",
    ))

    # Tag count footer
    tc = result.tag_counts
    if tc.has_epistemic:
        parts = []
        for key, (sym, style, label) in TAG_LABELS.items():
            count = getattr(tc, key)
            if count > 0:
                parts.append(f"[{style}][{sym}]×{count} {label}[/{style}]")
        console.print("  " + "  ".join(parts))

    # Retrieved chunks summary (dim)
    if result.chunks:
        top = result.chunks[0]
        console.print(
            f"  [dim]Top source: {top.doc_title} — {top.section} "
            f"(score {top.score:.3f}, {top.epistemic_type})[/]"
        )
    console.print()


# ── Interactive chat REPL ─────────────────────────────────────────────────────

def _chat_repl(engine) -> None:
    console.print(Rule("[bold]Interactive Chat[/]", style="cyan"))
    _print_quick_query_menu()

    while True:
        try:
            user_input = console.input("[bold cyan]You >[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/]")
            break

        if user_input == "menu":
            _print_quick_query_menu()
            continue

        if user_input == "history":
            console.print(f"[dim]Conversation turns: {engine.history_length()}[/]")
            continue

        if user_input == "clear":
            engine.clear_history()
            console.print("[dim]Conversation history cleared.[/]")
            continue

        # Quick-query shortcut (1–8)
        if user_input.isdigit():
            idx = int(user_input) - 1
            if 0 <= idx < len(QUICK_QUERIES):
                query = QUICK_QUERIES[idx]["query"]
                console.print(f"  [dim]→ {query}[/]")
            else:
                console.print(f"[yellow]Choose 1–{len(QUICK_QUERIES)}[/]")
                continue
        else:
            query = user_input

        # Run RAG
        with console.status("[dim]Thinking...[/]", spinner="dots"):
            try:
                result = engine.query(query)
            except Exception as e:
                console.print(f"[bold red]Error:[/] {e}")
                continue

        _render_response(result)


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
