# EpistemicRAG — Detailed Working Document
**Course:** 22AIE315 — Natural Language Processing  
**Institution:** Amrita Vishwa Vidyapeetham, Amritapuri  
**Authors:** Aman Backer M. (AM.SC.U4AIE23016) · Avikshith Arvind (AM.SC.U4AIE23025)  
**Guide:** Dr Veena Dileep

---

## Module Division

The system is cleanly split across two independent modules that connect through a shared data contract.

| Module | Owner | Files | Responsibility |
|---|---|---|---|
| **Module A — NLP Information Extraction** | Aman Backer M. | `pipeline.py`, `embeddings.py`, `vectorstore.py` | Read PDFs, detect epistemic stance, embed chunks, store vectors |
| **Module B — LLM Integration & RAG Interface** | Avikshith Arvind | `llm.py`, `rag.py`, `main.py` | LLM extraction, RAG query pipeline, interactive CLI |

**Connection point:** Module A produces `AnnotatedChunk` objects (text + vector + epistemic label). Module B consumes them for retrieval and passes them to the LLM as context.

---

## How the Two Modules Talk to Each Other

```
MODULE A (Aman)                         MODULE B (Avikshith)
──────────────────────────────          ──────────────────────────────
pipeline.py                             llm.py
  └─ reads PDF                            └─ calls HF cloud API
  └─ segments sections                    └─ extracts structured JSON
  └─ detects hedge/stance                 └─ conducts epistemic chat

embeddings.py                           rag.py
  └─ encodes text → vectors               └─ detects query intent
                                          └─ retrieves best chunks
vectorstore.py                            └─ builds RAG prompt
  └─ stores all chunks+vectors            └─ manages conversation
  └─ top-K / MMR / fusion     ──────▶
                                        main.py
       produces                           └─ runs 5-step pipeline
     AnnotatedChunk[]                     └─ interactive chat REPL
                                       consumes AnnotatedChunk[]
```

---

## MODULE A — NLP Information Extraction (Aman Backer M.)

### File 1: `pipeline.py`

This file does three things: read the PDF, break it into meaningful sections, and run a rule-based linguistic analysis on every sentence.

#### Step 1 — Reading the PDF

```python
def ingest_document(pdf_path) -> IngestedDoc:
```

We use the `pypdf` library to open the PDF and extract raw text page by page. Each page's text is concatenated into one large string called `full_text`. This is analogous to what a human does when they open a paper and read it top to bottom.

**Why pypdf?** It is a pure-Python, zero-dependency library. It works without needing any external tools, and runs on any machine including low-resource laptops.

#### Step 2 — Segmenting the Document into Sections

Scientific papers follow a predictable structure. We exploit this using **regular expressions**:

```python
SECTION_PATTERNS = [
    ("Abstract",      re.compile(r"^abstract$", re.I)),
    ("Introduction",  re.compile(r"^(\d+\.?\s*)?(introduction|background)$", re.I)),
    ("Methods",       re.compile(r"^(\d+\.?\s*)?(method(ology)?|approach|framework)$", re.I)),
    ...
]
```

The function `segment_document()` goes line by line through the paper. When it finds a line that matches one of the section heading patterns (like a line that says exactly "Abstract" or "3. Methods"), it starts a new section. Everything under that line until the next heading belongs to that section.

**Why does segmentation matter?** Because hedging language is not uniformly distributed across a paper. Methods sections tend to be definitive ("we used X"), while Discussion and Conclusion sections are highly speculative ("this may suggest", "future work could"). Knowing the section of each sentence dramatically improves stance classification.

#### Step 3 — Baseline Hedge/Stance Detection (BioScope Lexicon)

This is the core NLP component of Module A. It is inspired by:
- **Vincze et al. 2008** — the BioScope corpus, which manually annotated 20,924 biomedical sentences for hedges and negations
- **Farkas et al. 2010** — the CoNLL-2010 shared task on hedge detection

We implement a **rule-based lexicon approach** that requires no model download and runs in milliseconds.

**The hedge cue lexicon has 7 categories:**

| Category | Example cues | Why they signal speculation |
|---|---|---|
| Modal verbs | may, might, could | Direct uncertainty markers |
| Epistemic adverbs | possibly, probably, perhaps | Degree of belief modifiers |
| Epistemic adjectives | uncertain, unclear, potential | Describes uncertain state |
| Cognitive verbs | suggest, indicate, appear, seem | Indirect evidential claim |
| Approximators | approximately, roughly, about | Numeric uncertainty |
| Future phrases | future work, remains to be | Deferred claim |
| Limitation phrases | however, although, limitation | Concessive/adversative |

**The scoring algorithm per sentence:**

```
hedge_score       = min(hedge_cue_match_count / 3,  1.0)
definiteness_score = min(definite_cue_match_count / 2, 1.0)

if hedge_score > 0.3 AND hedge_score >= definiteness_score:
    stance = "speculative"
elif definiteness_score > 0.2 AND definiteness_score > hedge_score:
    stance = "definite"
else:
    stance = "neutral"
```

**Definite cues** assert confidence: *show, demonstrate, prove, confirm, we find, our method outperforms, significantly.*

**Example:**
- *"The results **may suggest** that this approach **could** be effective."*
  → hedge_matches = ["may", "suggest", "could"], hedge_score = 1.0 → `speculative`
- *"Our method **demonstrates** a 14% improvement, **confirming** the hypothesis."*
  → definitive_matches = ["demonstrates", "confirming"], definiteness_score = 1.0 → `definite`

#### Step 4 — Chunking for Embedding

Raw sections can be thousands of words — too long for an embedding model. We break each section into **overlapping 200-word windows with 40-word overlap**:

```
Section: [w1 w2 ... w500]
Chunk 0:  words 0–200
Chunk 1:  words 160–360   (40-word back-overlap)
Chunk 2:  words 320–520
```

The overlap ensures sentences near chunk boundaries are not split mid-idea. The References section is always skipped.

---

### File 2: `embeddings.py`

This file converts text into numbers that a computer can compare — specifically, a **384-dimensional vector** where semantically similar texts produce vectors that point in similar directions.

#### The Model: `all-MiniLM-L6-v2`

- A distilled version of MiniLM, trained for **sentence similarity**
- Produces 384-dimensional normalized float32 vectors
- Runs locally on CPU — no GPU, no API key needed after first download (~90 MB)
- Trained on over 1 billion sentence pairs using contrastive learning

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vector = model.encode("This paper demonstrates a novel approach", normalize_embeddings=True)
# → numpy array shape (384,), unit norm
```

**Why normalize?** When vectors have unit length, cosine similarity reduces to a dot product — much faster to compute.

#### Batch Embedding

When ingesting a full paper, we embed all chunks at once:

```python
vectors = embed_batch(texts)   # returns (N, 384) numpy matrix
```

This is far more efficient than encoding one at a time.

#### Cosine Similarity Formula

```
similarity(a, b) = (a · b) / (‖a‖ × ‖b‖)
```

A score of 1.0 means identical meaning; 0.0 means unrelated.

---

### File 3: `vectorstore.py`

This is the in-memory "database" that stores all processed chunks and retrieves the most relevant ones at query time.

#### Data Structure — `AnnotatedChunk`

```
id               → "paper.pdf__Methods__3"
text             → the 200-word text content
section          → "Methods" | "Discussion" | etc.
epistemic_type   → "definite" | "speculative" | "neutral"
hedge_score      → float 0–1 from BioScope analysis
definiteness_score → float 0–1 from BioScope analysis
vector           → numpy array (384,)
```

All vectors are stacked into a single `(N, 384)` numpy matrix for fast batch operations.

#### Retrieval Method 1 — Top-K (Pure Similarity)

```python
scores = matrix @ query_vector    # dot product → (N,) scores
return sorted_chunks[:k]
```

Fast but can return redundant results (3 nearly identical chunks from the same paragraph).

#### Retrieval Method 2 — MMR (Maximal Marginal Relevance)

MMR solves redundancy by balancing **relevance** to the query and **diversity** among selected chunks:

```
MMR(candidate) = λ × sim(candidate, query) − (1−λ) × max_selected sim(candidate, selected)
```

λ = 0.65 by default. At each step, it picks the candidate that is most relevant to the query but least similar to what is already selected.

**Example:** If chunks 1, 2, 3 are all from the Abstract and nearly identical, MMR picks chunk 1, then prefers chunk 4 (from Discussion) over chunk 2 for the second selection.

#### Retrieval Method 3 — Epistemic Fusion Retrieval

The most sophisticated method, designed for our use case:

```python
general     = mmr(query_vec, k=4)                                   # diverse general results
definite    = top_k(query_vec, 2, filter={"epistemic_type": "definite"})
speculative = top_k(query_vec, 2, filter={"epistemic_type": "speculative"})
return deduplicate_and_merge(general, definite, speculative)
```

This ensures the LLM always sees both confident claims and speculative ones — enabling genuinely balanced epistemic responses.

---

## MODULE B — LLM Integration & RAG Interface (Avikshith Arvind)

### File 4: `llm.py`

This file handles all communication with the cloud-hosted LLM via **Groq's free API**.

#### Why Groq + Llama-3.3-70B?

| Property | Value |
|---|---|
| Model | `llama-3.3-70b-versatile` |
| Parameters | 70 billion |
| Context window | 128,000 tokens |
| Runs where | Groq's LPU cloud (not locally) |
| Cost | **Completely free** (14,400 req/day) |
| Speed | ~275 tokens/sec (custom LPU hardware) |
| Strengths | Strong instruction-following, structured JSON output, scientific text understanding |

Nothing runs locally for the LLM. Every call sends an HTTP POST to `api.groq.com`.

#### Rate Limit Handling

Groq's free tier allows **12,000 tokens per minute (TPM)**. We send ~1,200 words of paper text per extraction call (~5,500 tokens total including prompt + output). If the rate limit is hit, the client automatically waits and retries:

```python
for attempt in range(3):
    resp = requests.post(GROQ_URL, ...)
    if resp.status_code == 429:          # rate limited
        wait = parse_wait_time(resp)      # e.g. 13.86s
        time.sleep(wait + 2)             # wait + buffer
        continue                         # retry
```

#### Task 1 — Structured Extraction (`extract_from_text`)

We send the full paper text (up to 12,000 words) to the LLM with a carefully engineered prompt:

```
SYSTEM: "Return ONLY raw JSON. No markdown, no explanation."
USER:   "Analyse paper. Return JSON matching this schema:
         { title, authors, claims[], gaps[], limitations[], hedge_markers[] }
         'definite' = shows/proves/confirms
         'speculative' = may/might/suggest..."
```

The response contains:
- **Claims** (≤5): each labelled `definite` or `speculative` with evidence
- **Gaps** (≤4): labelled `explicit` or `implicit`
- **Limitations** (≤4): with section attribution
- **Hedge markers**: distinct hedging phrases found

**Note on truncation:** Due to the 12K TPM free limit, we send the first ~1,200 words of the paper (abstract + early introduction). The full paper is still indexed in the vector store — all 32 chunks from the full 20-page document are available for retrieval during chat.

#### Task 2 — Epistemic Chat (`epistemic_chat`)

The system prompt defines the epistemic marker system:

```
[D] Definite claim   — confident findings (shows, demonstrates, proves)
[S] Speculative claim — hedged/uncertain (may, might, suggest, appear)
[G] Research gap     — open question / future work
[L] Limitation       — stated constraint or boundary

Rules:
1. Use markers inline immediately before relevant statements
2. Ground every claim in retrieved context. Do NOT hallucinate.
3. End EVERY response: "Epistemic summary: [D]×N [S]×N [G]×N [L]×N"
```

**Why is this novel?** Standard RAG chatbots say "the paper claims X." Our system says: "[D] the paper demonstrates X with F1=0.87 [S] though this may not generalise beyond biomedical text [L] the authors note they only tested on abstracts."

---

### File 5: `rag.py`

This file orchestrates the full question-answering pipeline.

#### Query Intent Detection

Before retrieval, we analyse what kind of information the user wants:

```python
if "confident" / "definite" / "proves" → focus_type = "definite"   → boost definite chunks
if "speculative" / "hedge" / "uncertain" → focus_type = "speculative" → boost speculative chunks
if "method" / "approach" → section_hint = "Methods"
if "limitation" / "drawback" → section_hint = "Discussion"
if "compare" / "versus" → is_comparative = True
```

#### Full Query Pipeline (10 Steps)

```
1.  embed(user_query)              → 384-dim query vector
2.  detect_intent(query)           → focusType, sectionHint, isComparative
3.  epistemic_retrieval(vec, k=7)  → 7 diverse chunks (general)
4.  if focusType: top_k(vec, 4)    → type-filtered boost chunks added
5.  deduplicate + cap at 8         → final retrieval set
6.  build_knowledge_summary()      → text summary of all loaded docs
7.  llm.epistemic_chat(...)        → call Llama-3.3-70B via Groq API
8.  parse_epistemic_tags(response) → count [D], [S], [G], [L]
9.  update history (max 10 turns)  → append turn
10. return RAGResult               → response + chunks + intent + tag counts
```

#### Epistemic Tag Parsing

```python
for match in re.finditer(r"\[([DSGL])\]", response):
    counts[match.group(1)] += 1
```

These counts display as a summary badge in the terminal.

---

### File 6: `main.py`

The entry point that ties everything together.

#### The 5-Step Pipeline (runs once per PDF)

```
[1/5] PDF Ingestion          → pipeline.ingest_document(path)
[2/5] LLM Feature Extraction → llm.extract_from_text(full_text, filename)
[3/5] Metadata Fusion        → _annotate_chunks(chunks, baseline, extraction)
[4/5] Embedding              → embeddings.embed_batch(all_chunk_texts)
[5/5] Build Vector Store     → vectorstore.add_chunks(annotated + vectors)
```

**Step 3 — Metadata Fusion (where both modules meet):**
1. Check if any LLM claim text (first 60 chars) appears in chunk → assign that claim's type
2. If no match → use baseline section average stance (BioScope)

#### Interactive Chat REPL

```
You > _           → free-form question
You > 1–8         → quick-query shortcuts
You > clear       → reset conversation history
You > quit        → exit
```

---

## End-to-End Data Flow

```
PDF File
   │
   ▼
[pipeline.py] extract text (pypdf)
   │
   ├─────────────────────────────────────┐
   ▼                                     ▼
[pipeline.py]                     [llm.py via Groq API]
 segment sections                  extract structured JSON
 BioScope hedge detection           claims, gaps, limitations
 → BaselineResult                  → ExtractionResult (1200-word window)
   │                                     │
   ▼                                     │
[pipeline.py]                            │
 chunk into 200-word windows             │
 (FULL document — all 32 chunks)         │
 → Chunk[]                               │
   │                                     │
   └──────────────┐ ┌───────────────────┘
                  ▼ ▼
           [main.py: _annotate_chunks()]
            Fusion: LLM match + BioScope fallback
            → AnnotatedChunk[] (with epistemic_type)
                   │
                   ▼
           [embeddings.py]
            embed_batch() → (N, 384) numpy matrix
            Model loaded lazily here (first time only)
                   │
                   ▼
           [vectorstore.py]
            add_chunks() → indexed in memory
                   │
            ─── SYSTEM READY ───
                   │
            User asks question
                   │
                   ▼
           [rag.py]
            embed → intent detect → epistemic_retrieval
            → 8 best AnnotatedChunks
                   │
                   ▼
           [llm.py]
            epistemic_chat() → Llama-3.3-70B via Groq API
            → response with [D][S][G][L] tags inline
                   │
                   ▼
           [main.py]
            render coloured response in terminal
            show tag count badges
```

---

## How to Run

```bash
cd /Users/amanbacker/Documents/nlp/epistemic-rag-py

# Step 1: Get a FREE Groq API key (2 min)
# → https://console.groq.com → API Keys → Create
# Key starts with gsk_...

# Step 2: Create a .env file and add your key
echo "GROQ_API_KEY=gsk_your_key_here" > .env

# Step 3: Install dependencies (if not already done)
pip install pypdf sentence-transformers requests numpy rich python-dotenv

# Step 4: Run the pipeline
python main.py --pdf your_paper.pdf

# Multiple PDFs:
python main.py --pdf paper1.pdf paper2.pdf
```

### What happens when you run it

```
[1/5] PDF Ingestion         → reads all pages, segments sections, runs BioScope
[2/5] LLM Extraction        → sends first 1200 words to Llama-3.3-70B via Groq
[3/5] Metadata Fusion       → merges LLM labels with BioScope per chunk
[4/5] Embedding             → downloads all-MiniLM-L6-v2 (once, ~90MB), encodes 32 chunks
[5/5] Build Vector Store    → stores (32 × 384) matrix in memory
─── System ready → interactive chat REPL ───
```

---

## Key Technical Concepts Glossary

| Concept | File | What it does |
|---|---|---|
| **Epistemic stance** | pipeline.py, rag.py | Classifying claims as definite/speculative/neutral |
| **BioScope lexicon** | pipeline.py | 7-category hedge cue list from Vincze et al. 2008 |
| **Sentence embeddings** | embeddings.py | Dense vector representations of text meaning |
| **Cosine similarity** | vectorstore.py | Measure of semantic closeness (−1 to 1) |
| **MMR** | vectorstore.py | Retrieval balancing relevance and diversity |
| **RAG** | rag.py + llm.py | Augmenting LLM answers with retrieved document context |
| **Epistemic fusion retrieval** | vectorstore.py | Force-include both definite and speculative chunks |
| **Prompt engineering** | llm.py | Instructing LLM to use [D][S][G][L] tags inline |
| **Intent detection** | rag.py | Query analysis to steer retrieval toward relevant chunk types |
| **Metadata fusion** | main.py | Combining rule-based + LLM epistemic labels per chunk |
