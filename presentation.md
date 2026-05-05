# EpistemicRAG — Mid-Review Presentation
## 22AIE315 — Natural Language Processing

**Authors:** Aman Backer M. (AM.SC.U4AIE23016) · Avikshith Arvind (AM.SC.U4AIE23025)  
**Guide:** Dr Veena Dileep  
**Institution:** Amrita Vishwa Vidyapeetham, Amritapuri · B.Tech CSE (AI)

---

## 1. Introduction

Scientific research is advancing at an unprecedented pace. Researchers and students must regularly engage with large volumes of academic literature to stay current, evaluate findings, and identify open problems. However, simply reading a paper is not enough — a critical reader must understand:

- **Which claims are confidently stated** versus **which are speculative or hedged**
- **What limitations** the authors themselves acknowledge
- **What research gaps** remain open for future investigation
- **How to interactively explore** the paper's content without re-reading it from scratch

Today's AI tools either provide generic summaries or narrow factual retrieval — neither approach tells you *how confident the paper is* about a given claim. A researcher who treats a speculative suggestion ("this *may* improve performance") as a confirmed finding risks building flawed work on shaky foundations.

**EpistemicRAG** addresses this gap by combining classical NLP (hedge/stance detection based on the BioScope corpus), neural semantic embeddings, and a large language model into a single integrated pipeline. The result is a system that can ingest a scientific PDF and answer questions like: *"What are the confident findings?"*, *"What does the paper admit is uncertain?"*, and *"What open questions remain?"* — all within a conversational interface that clearly distinguishes certainty levels using structured epistemic markers: `[D]`, `[S]`, `[G]`, `[L]`.

---

## 2. Problem Statement

Researchers and students face significant challenges in critically analysing scientific papers beyond surface-level reading. Existing systems fail to extract the structured insights crucial for research comprehension:

1. **Claim uncertainty is invisible** — summarisation tools state claims without conveying the author's confidence level. A hedged suggestion (*"results suggest X may hold"*) appears identical to a confirmed finding (*"results demonstrate X"*) in most summaries.

2. **Limitations and gaps are buried** — they are scattered across Discussion and Conclusion sections, rarely extracted and surfaced prominently for the reader.

3. **Conversational systems lack epistemic grounding** — existing RAG-based document chatbots retrieve relevant passages and generate answers, but treat all retrieved text as equally reliable, ignoring the author's own epistemic stance.

4. **Abstract-only analysis misses the full picture** — the majority of existing tools and datasets operate on abstracts only, missing methodology caveats, result qualifications, and discussion-level hedging.

**Formal Problem Statement:**  
Given a scientific PDF document, design and implement an end-to-end system that:
(a) extracts claims and classifies them as **definite** or **speculative**,
(b) identifies **research gaps** and **limitations**,
(c) provides a **conversational interface** where every answer is grounded in retrieved document context and annotated with its **epistemic certainty level**.

---

## 3. Objectives of the Project

1. **Implement a rule-based hedge/stance detection module** using the BioScope-derived lexicon to classify sentences as definite, speculative, or neutral — without any LLM cost.

2. **Develop a structured LLM extraction pipeline** using prompt engineering to extract claims, research gaps, and limitations as structured JSON from full paper text.

3. **Build an epistemic-aware vector knowledge base** by fusing rule-based and LLM-derived annotations, embedding all chunks with a neural sentence encoder, and storing them with epistemic type labels.

4. **Implement Maximal Marginal Relevance (MMR) retrieval** with an epistemic fusion variant that intentionally retrieves both definite and speculative chunks for balanced LLM responses.

5. **Design an epistemic prompting system** that instructs the LLM to use inline `[D]`, `[S]`, `[G]`, `[L]` markers and conclude every response with a structured epistemic summary count.

6. **Deliver a functional terminal-based interactive interface** that processes PDFs, runs all pipeline steps, and enables multi-turn epistemic question answering.

---

## 4. Literature Review

### 4.1 Survey of 15 Relevant Papers

| # | Author(s) | Year | Venue | Core Method | Limitation Identified |
|---|---|---|---|---|---|
| 1 | Achakulvisut et al. | 2019 | arXiv | Bi-LSTM + transfer learning (PubMed RCT) for claim classification | Abstract-only; F1 improvements of 14% suggest room for enhancement |
| 2 | Wei et al. | 2023 | CEUR WS 3451 | Supervised contrastive learning for claim extraction | Limited labelled data; domain adaptation unexplored |
| 3 | Vincze et al. | 2008 | BMC Bioinformatics | BioScope corpus: 20,924 sentences annotated for hedge/negation | 90% of some speculative keywords are not actually hedging |
| 4 | Wadden et al. | 2020 | EMNLP (A*) | BERT-to-BERT pipeline for scientific claim verification (SciFact) | Dataset limited to 1,409 claims; abstract-only |
| 5 | Wadden et al. | 2022 | Findings EMNLP | SciFact-Open: 500K abstracts; evidence pooling from 4 SOTA models | F1 drops 15+ points in open-domain setting |
| 6 | Lewis et al. | 2020 | NeurIPS (A*) | RAG: parametric + non-parametric memory for open-domain QA | Updating knowledge requires full reindexing |
| 7 | Gao et al. | 2024 | arXiv (Survey) | Survey of Naive, Advanced, Modular RAG paradigms | Limited discussion of domain-specific RAG in scientific contexts |
| 8 | Al-Azani et al. | 2024 | JMIR Formative | LDA + keyword matching for research gap detection (CORD-19) | Abstract-only; keyword approach misses implicit gaps |
| 9 | Singh et al. | 2025 | arXiv | RAG with BERT/RoBERTa/Llama on SciClaimHunt (full papers) | Struggles with very long documents |
| 10 | Zhang et al. | 2025 | Scientific Data | CliniFact: BioBERT vs. Llama3-70B for clinical claim verification | Discriminative models outperform LLMs (80.2% vs 53.6%) |
| 11 | Ding et al. | 2024 | arXiv | LLM prompting for limitation generation (LimGen dataset, 4,068 ACL papers) | >50% of limitations not deducible from paper text alone |
| 12 | Wang et al. | 2025 | arXiv | Multimodal claim verification (tables, figures) — SciClaimEval | Multimodal models still struggle with complex scientific reasoning |
| 13 | Cohan et al. | 2018 | NAACL-HLT (A) | Discourse-aware encoder-decoder for summarisation (ArXiv + PubMed) | Evaluation limited to ROUGE; long documents pose memory constraints |
| 14 | Farkas et al. | 2010 | CoNLL 2010 | ML for sentence-level hedge detection and scope resolution | Best systems ~85% F1; cross-domain generalisation difficult |
| 15 | Ji et al. | 2025 | arXiv | Multi-agent system (MARG) for limitation generation from ICLR 2025 | LLMs produce general limitations without deep analysis |

### 4.2 Thematic Grouping

**Hedge/Stance Detection (Papers 3, 14):**  
The BioScope corpus (Vincze 2008) established the gold standard for hedge detection with linguist-annotated sentence-level scope. Farkas et al. 2010 (CoNLL shared task) confirmed ~85% F1 as the upper bound for ML-based approaches. Both confirm that rule-based lexicons are competitive baselines with zero inference cost.

**Scientific Claim Extraction (Papers 1, 2, 4, 5):**  
From Bi-LSTM to contrastive learning to BERT pipelines — the trend is toward more powerful encoders but still primarily operating on abstracts. SciFact (Wadden 2020) remains the standard benchmark.

**RAG Systems (Papers 6, 7, 9):**  
Lewis et al. 2020 introduced the RAG paradigm that combines a dense retriever with a seq2seq generator. Gao et al. 2024 surveyed its evolution into Advanced and Modular RAG. Singh et al. 2025 applied RAG to full-paper scientific claim verification but struggled with document length.

**Research Gap & Limitation Detection (Papers 8, 11, 15):**  
All three use LLMs or keyword matching — no system combines rule-based stance detection with LLM extraction and conversational querying.

---

## 5. Research Gap and Novelty of the Project

### Identified Gaps from the Literature

**Gap 1 — No Integrated System:**  
Claim extraction, hedge detection, limitation identification, and conversational QA have been studied as *isolated tasks*. No system combines all four into a unified end-to-end pipeline.

**Gap 2 — Abstract-Only Analysis:**  
SciFact, BioScope, SciCE all operate on abstracts. The most informative epistemic content — methodology caveats, result qualifications, limitation sections — lives in the full paper body.

**Gap 3 — RAG Systems are Epistemically Blind:**  
Existing RAG chatbots retrieve text and generate answers, but never distinguish between confident findings and speculative proposals. This risks presenting hedged suggestions as established facts.

**Gap 4 — Keyword-Driven Gap Detection:**  
Al-Azani et al. 2024 used keywords ("future work", "unknown") to detect gaps. This misses implicit gaps — areas the paper *failed to address* without explicitly stating so.

**Gap 5 — Domain Restriction:**  
Most work is biomedical. Generalisation to CS, NLP, social science, and interdisciplinary papers is largely untested.

### Our Novelty and Contributions

| Contribution | What makes it novel |
|---|---|
| **Unified multi-task pipeline** | First system to combine hedge detection + claim extraction + gap identification + RAG in one pipeline |
| **Epistemic-aware RAG** | LLM responses use [D]/[S]/[G]/[L] inline markers — no prior RAG system does this |
| **Dual-branch ingestion** | Rule-based BioScope baseline AND LLM extraction run in parallel; fused before embedding |
| **Epistemic fusion retrieval** | Vector store retrieval that force-includes both definite and speculative chunks |
| **Full-text analysis** | Processes complete papers, not just abstracts |
| **Reproducible blueprint** | Entire system runs from a single command with a free Groq API key (console.groq.com) |

---

## 6. Dataset / Implementation Details

### Datasets Referenced from Literature (for Evaluation/Validation)

| Dataset | Papers | Size | Used for |
|---|---|---|---|
| **BioScope Corpus** | Vincze 2008 | 20,924 sentences | Ground truth for hedge detection baseline validation |
| **SciFact** | Wadden 2020 | 1,409 claims + abstracts | Scientific claim verification benchmark |
| **SciCE** | Wei 2023 | 1,500 biomedical abstracts | Claim extraction benchmark |
| **LimGen** | Ding 2024 | 4,068 ACL papers | Limitation identification benchmark |

> Note: For the mid-review, the system is demonstrated on uploaded academic PDFs as input, with BioScope as the baseline reference for hedge detection accuracy.

### Implementation Stack

| Component | Technology | Details |
|---|---|---|
| **Language** | Python 3.10 | No JavaScript/browser dependencies |
| **PDF Parsing** | `pypdf ≥ 4.0` | Page-by-page text extraction |
| **Embeddings** | `sentence-transformers ≥ 3.0` | `all-MiniLM-L6-v2` (384-dim, local CPU) |
| **LLM** | `groq` via `requests` | `llama-3.3-70b-versatile` (Groq cloud, **free**, 12K TPM) |
| **Vector operations** | `numpy ≥ 1.26` | In-memory cosine similarity and MMR |
| **Environment** | `python-dotenv ≥ 1.0` | Secure API key management via `.env` files |
| **Terminal UI** | `rich ≥ 13.0` | Colour panels, tables, progress bars |

### System Parameters

| Parameter | Value | Rationale |
|---|---|---|
| Chunk window | 200 words | Fits within MiniLM's 256-token limit |
| Chunk overlap | 40 words | Prevents boundary sentence splitting |
| Embedding dim | 384 | all-MiniLM-L6-v2 output size |
| Retrieval k | 7 (general) + 4 (boost) → cap 8 | Balances context richness and LLM prompt length |
| MMR λ | 0.65 | Slight preference for relevance over diversity |
| Candidate pool (MMR) | 20 | Large enough pool for diverse selection |
| History depth | 10 turns | Multi-turn coherence without context overflow |
| LLM temperature | 0.1 (extraction), 0.3 (chat) | Low for structured output; slightly higher for prose |
| Max paper words to LLM | 1,200 | ~5,500 tokens total, safely under 12K TPM free limit |
| LLM max output tokens | 1,500 (extraction), 1,024 (chat) | Prevents truncated JSON; balanced chat responses |

---

## 7. Methodology / System Architecture

### 7.1 High-Level Architecture

The system is structured as **two concurrent loops** sharing a central vector knowledge base:

```
                    ┌─────────────────────────┐
                    │    EpistemicRAG System   │
                    └───────────┬─────────────┘
                                │
              ┌─────────────────┴──────────────────┐
              ▼                                     ▼
   LOOP 1: Ingestion                      LOOP 2: Query
   (once per PDF)                         (once per user question)
```

### 7.2 Loop 1 — Knowledge Base Ingestion

**Trigger:** Called once per uploaded PDF.

```
[Upload PDF]
     │
     ▼
[Extract Text + Segment into Sections]
  → Abstract, Introduction, Methods, Experiments, Discussion, Conclusion
     │
  ┌──┴──────────────────────────────────────────────┐
  ▼  Branch A (local, instant)                       ▼  Branch B (Groq cloud)
[Baseline Hedge Detection]                    [LLM Feature Extraction]
 BioScope lexicon                              Llama-3.3-70B via Groq API
 7-category hedge cues                         Structured JSON output:
 Per-sentence scoring                           - Claims (definite/speculative)
 → stance: definite/speculative/neutral         - Gaps (explicit/implicit)
                                                - Limitations (with section)
                                                - Input: first 1200 words only
  └──────────────────────┬──────────────────────────┘
                         │  FUSION
                         ▼
[Annotate Chunks] → each chunk gets epistemic_type
[Embed Chunks]    → all-MiniLM-L6-v2 → (N, 384) vectors  ← loaded lazily here
[Store in VectorDB] → indexed in-memory numpy matrix
                         │
                         ●  (Knowledge base ready — full 32 chunks from all 20 pages)
```

**Why two branches?**  
Branch A (BioScope) is zero-cost, runs locally, and handles ALL sentences. Branch B (LLM) is more intelligent but only covers explicitly mentioned claims. Fusing both gives full coverage: even chunks not matched by the LLM get a stance label from the baseline.

### 7.3 Loop 2 — Interactive Query and Response

**Trigger:** Once per user message.

```
[User Query]
     │
     ▼
[1. Embed Query]  → all-MiniLM-L6-v2 → 384-dim vector
     │
     ▼
[2. Detect Intent]
  "confident findings?" → focusType = definite
  "what are the gaps?" → sectionHint = Conclusion
  "compare papers?" → isComparative = True
     │
     ▼
[3. Epistemic Fusion Retrieval]
  MMR general (k=4)
  + top-2 definite chunks (forced)
  + top-2 speculative chunks (forced)
  → 8 best AnnotatedChunks
     │
     ▼
[4. Build RAG Prompt]
  System: epistemic marker rules ([D][S][G][L])
  Context: 8 retrieved chunks with stance labels
  History: last 10 turns
  Query: user question
     │
     ▼
[5. Generate Response via Llama-3.3-70B]
  → paragraph answer with inline [D][S][G][L] markers
  → ends with "Epistemic summary: [D]×N [S]×N [G]×N [L]×N"
     │
     ▼
[6. Parse + Render in Terminal]
  → colour-coded tags
  → tag count badge
  → top source attribution
     │
     ▼
[Next Question]  ← multi-turn history maintained
```

### 7.4 Epistemic Tag System

| Tag | Colour | Meaning | When LLM uses it |
|---|---|---|---|
| `[D]` | Green | Definite claim | Confident finding: shows, demonstrates, achieves, proves |
| `[S]` | Purple | Speculative claim | Hedged: may, might, could, suggest, appear, seem |
| `[G]` | Blue | Research gap | Open question, future work, unexplored area |
| `[L]` | Amber | Limitation | Stated constraint, drawback, boundary condition |

### 7.5 Module Responsibilities

**Module A — NLP Information Extraction (Aman Backer M.)**

```
pipeline.py   → PDF → text → sections → BioScope hedge detection → chunks
embeddings.py → text → 384-dim vectors (all-MiniLM-L6-v2, local CPU)
vectorstore.py → in-memory store → top-K / MMR / epistemic fusion retrieval
```

**Module B — LLM Integration & RAG Interface (Avikshith Arvind)**

```
llm.py    → Groq API calls → structured extraction + epistemic chat
rag.py    → intent detection → retrieval coordination → history management
main.py   → pipeline orchestration → terminal REPL → rich UI rendering
```

### 7.6 Experimental Results (Current / Preliminary)

> Full quantitative evaluation against BioScope and SciFact benchmarks is planned. Preliminary observations from running the system on sample NLP papers:

| Observation | Finding |
|---|---|
| **BioScope baseline** | Correctly identifies modal verbs and cognitive verbs as hedge cues; top cues on demo paper: *could (25), propose (19), can (12), however (9), would (8)* |
| **Section distribution** | Discussion and Conclusion sections produce ~3× more speculative sentences than Introduction and Methods |
| **System runs end-to-end** | Full pipeline confirmed working: 20 pages → 32 chunks → embedded → interactive chat REPL |
| **LLM extraction quality** | Llama-3.3-70B produces well-structured JSON; extracts claims and gaps from abstract+intro window reliably |
| **MMR vs. Top-K** | MMR retrieval shows noticeably higher diversity; avoids returning 5 nearly-identical chunks from the same section |
| **Epistemic marker usage** | LLM consistently applies [D]/[S] markers when given explicit system prompt instructions; [G] and [L] used when relevant sections retrieved |
| **Multi-turn coherence** | History-bounded chat maintains context correctly across up to 10 turns without topic drift |

### 7.7 Planned Evaluation

| Task | Metric | Benchmark Dataset |
|---|---|---|
| Hedge detection | F1 at sentence level | BioScope corpus |
| Claim extraction | Precision, Recall, F1 | SciCE dataset |
| Gap identification | Manual taxonomy evaluation | LimGen dataset |
| RAG quality | Faithfulness to retrieved context | Human evaluation |
| Epistemic accuracy | Correct [D]/[S]/[G]/[L] label rate | SciFact labels |
| Baseline vs. LLM | Head-to-head F1 comparison | BioScope + SciCE |
| TF-IDF vs. neural | Retrieval precision@K | SciFact claims |

---

*Presented for 22AIE315 NLP Mid-Review · Amrita Vishwa Vidyapeetham, Amritapuri*
