# mylaw-rag — graph-aware RAG over Malaysian federal legislation

Retrieval and grounded question answering over the **Laws of Malaysia**, sourced
live from the Attorney General's Chambers portal (`lom.agc.gov.my`).

The point of this project is not that it does RAG over PDFs. It is that statute
text breaks most of the defaults a generic RAG pipeline ships with, and each
stage here exists to fix a specific one of those breakages — measurably.

---

## Pipeline

```
AGC portal (887 Acts)
   │  hidden DataTables JSON endpoint, not the rendered HTML
   ▼
catalogue.jsonl ──► curated 40-Act corpus ──► PDFs
   │
   ▼  structure-aware parse (NOT fixed-window chunking)
7,455 sections ──► 8,949 chunks, each anchored to a citable section
   │
   ├──► dense index    (FAISS, multilingual bi-encoder)
   ├──► lexical index  (BM25 over statutory identifiers)
   └──► citation graph (networkx, 4,411 typed cross-reference edges)

query ─► dense ─┐
       ─► BM25 ─┴─► RRF fusion ─► cross-encoder rerank ─► graph expansion
                                                        ─► authority prior ─► answer
```

---

## Why each stage is there

### 1. The data source hides its data

`lom.agc.gov.my/principal.php` serves an **empty `<table>`**. Every row arrives
from a server-side DataTables endpoint (`json-updated-2024.php`) via POST.
Scraping the rendered page returns zero PDFs; the harvester talks to that
endpoint directly and gets all 887 principal Acts with English and Malay PDFs,
Act numbers, and "in force as at" dates.

### 2. Sections, not sliding windows

A fixed-size splitter run over statute text produces chunks that:

- straddle the boundary between s. 216 and s. 217, so a retrieved passage
  cannot be attributed to either;
- separate the **marginal note** — the drafter's own one-line summary of the
  provision, and the single best retrieval signal in the document — from the
  operative words;
- surface paragraph "(c) causes grievous hurt" with no indication of what
  it is a paragraph *of*.

Here the **section is the unit**, because the section is what Malaysian law is
cited by. Chunks below section level carry the full structural path
(Act → Part → section → marginal note) into both the embedding and the citation.

The parser handles three reprint typesetting conventions that each silently
destroy naive parsing:

| Convention | What breaks | Handling |
|---|---|---|
| `ARRANGEMENT OF SECTIONS` front matter | Every section number appears with its marginal note and an empty body — a full set of plausible fake sections | Body start located via the long title (`"An Act to …"`); front matter discarded |
| Marginal note wraps across lines | Heading truncated to its last fragment | Candidate heading lines accumulate, cleared by any line ending like prose |
| Marginal note is printed *above* its section number | By the time a note is recognised it has already been buffered into the **previous** section, so every section ends with the next one's heading | The buffered heading lines are handed back when the section is closed |
| **Lettered sections set in small caps** | Extract as **lowercase** (`60a.`, `17a.`, `60fa.`) | Case-insensitive matching, normalised to `60A`/`17A`/`60FA` |

That last one is not cosmetic. An uppercase-only pattern silently dropped
**844 sections** across this corpus — every provision inserted by amendment,
including MACC Act **s. 17A** (corporate liability for corruption) and
Employment Act **ss. 60A–60P** (hours of work). Those are among the most
practically important provisions in force, and nothing about the failure was
visible in the output: the pipeline ran clean and simply never returned them.

### 3. Hybrid retrieval, because legal queries carry two kinds of signal

- **Dense** closes the paraphrase gap. *"can my boss fire me for being
  pregnant"* has no lexical overlap with *"termination of service of a female
  employee during maternity leave"*.
- **BM25** handles what embeddings are worst at: exact identifiers. `section
  17A`, `Act 613`, `P.U. (A) 261/1971` mean their exact form; an embedding puts
  `17A` next to `17B`.

Legal questions routinely contain both in one sentence, so the two run in
parallel and are fused per query rather than routed.

Fusion is **Reciprocal Rank Fusion**, which combines *ranks* rather than scores
— FAISS inner product and BM25 live on incomparable scales, and calibrating
them per query is fragile.

### 4. Cross-encoder reranking

The bi-encoder embeds query and passage independently, so it cannot model their
interaction. That makes it fast enough to index 8,949 chunks and blunt enough to
confuse the pairs statute text is full of: an offence and its defence, a duty
and its exemption, a power and the limit on it. The cross-encoder reads both
together and rescores the ~40 fused candidates.

### 5. GraphRAG — the part similarity search cannot do

Cross-references are extracted into a typed citation graph. Malaysian drafting
makes this unusually precise: every reference to another Act carries its number
in brackets — *"...in the Credit Reporting Agencies Act 2010 **[Act 710]**"* —
which removes the hardest part of citation resolution.

Edges are typed, because the relations differ in what they mean for retrieval:

| Edge | Meaning |
|---|---|
| `subject_to` | the target can invert the source's meaning |
| `defines` | the source takes its meaning from the target |
| `repeals` | temporal signal |
| `cites` | plain cross-reference |

**Expansion.** Companies Act 2016 **s. 131** reads:

> *"**Subject to section 132**, a company may only make a distribution to the
> shareholders out of profits of the company available if the company is
> solvent."*

Answered from s. 131 alone, a question about paying a dividend gets a rule with
its central condition missing. **Section 132** carries the operative machinery —
board authorisation, and the solvency test the directors must actually satisfy.
Its text is about authorisation and solvency and looks nothing like a query
phrased around dividends, so similarity search does not return it. The
`subject_to` edge does, every time.

The same shape recurs across the corpus — AMLA s. 11 (prohibited disclosure of
information obtained from the competent authority) is expressly subject to
s. 12 (permitted disclosure), which states the opposite and would never be
retrieved by a query about prohibition.

Expansion walks **every** retrieved hit, not a top slice of them. An earlier
version seeded from the top 3, which made the stage hostage to a ranking it does
not control: once reranking moved s. 131 to rank 4, s. 132 was never fetched at
all, and the stage's measured contribution collapsed to zero. Seeding from all 8
hits restores it (Support@10 0.571 → 0.607) and cannot cost anything at the top,
because expansion only ever appends below the direct hits. Raising the
per-section neighbour limit from 3 to 5 changed nothing at any setting, which is
what identifies the seeds — rather than the branching — as the constraint.

**Importance.** *"What matters here?"* is unanswerable from embeddings — every
chunk is equally a chunk. It is answerable from citation structure. PageRank
over the reference graph surfaces the load-bearing provisions:

```
Companies Act 2016 s. 7    "When corporations deemed to be related"   ← 17 sections defer to it
FSA 2013 s. 262            "Opportunity to make representations"      ← 10
IFSA 2013 s. 273           "Opportunity to make representations"      ← 11
National Land Code s. 14   "Power of State Authority..."              ← 11
```

These are the provisions the rest of the statute is wired through — the
related-corporations test that dozens of company-law duties turn on, and the
procedural fairness sections every enforcement power in the banking Acts routes
into. None of them would stand out by text similarity.

A sanity check worth running on any centrality claim: mean in-degree of the top
50 scored sections is **5.98** against a corpus mean of **0.48**. An earlier
version of this code reversed the graph before running PageRank, which scores
the opposite quantity — how many provisions a section *cites* — and produced
top-ranked sections with in-degree 0. The in-degree check is what caught it.

Authority is normalised **per Act**, because raw PageRank tracks statute size:
the 744-section Companies Act would otherwise outrank the 12-section Computer
Crimes Act at every position, which says nothing about the provisions
themselves.

It is applied as a **weak prior** (`authority_weight = 0.15`), not a ranker.
Authority describes the corpus, not the query — s. 2 of an Act is important in
general and almost never the answer to a specific question. Weighted heavily, it
drags the same few hub sections into every result set.

### 6. Every citation is checkable against the page it came from

Rule 1 of the prompt is *cite everything*. A citation the reader cannot verify
only moves the trust problem somewhere less visible, so each one is a link back
to the printed page.

Clicking a citation in the answer — or any provision in the source list — opens
the section in a drawer showing the **PDF page with the exact retrieved words
highlighted**, plus the full section around them, so it is obvious what the
model was shown and what it was not.

Anchoring the highlight is the interesting part. The text the retriever holds is
not the text on the page: it has been through running-header stripping,
whitespace collapsing, print-artifact removal, and for later chunks of a long
section a synthetic lead-context prefix. Character offsets are meaningless and
substring search fails. What survives all of it is the **word sequence**, so the
match runs on normalised word tokens — the chunk's first tokens are located in
the page's word list to fix the start, its last tokens to fix the end, and
PyMuPDF's per-word rectangles are merged by line to paint the span. It resolves
**299 of 300** sampled chunks, spans page breaks, and degrades to showing the
page unhighlighted rather than guessing.

This is also a debugging surface, and it earned that on the first page rendered.
The highlight for Companies Act s. 131 visibly ran one line too far, over the
words *"Distribution only if company is solvent"* — which is s. **132**'s
marginal note. The parser had been appending each section's heading to the
*previous* section's body (see the table above). Every section in the corpus
carried a stray line of the next one into its embedding, its BM25 statistics and
the extracts sent to the model. Nothing in the metrics had flagged it; one
rendered page did.

### 7. Cite or abstain

Generation is constrained to the retrieved extracts, must cite every
proposition at section level, must surface qualifying provisions present in
context, and must state the "as at" date. A confidently invented section number
is the worst available failure mode: it is precisely what a user cannot check.

---

## Usage

```bash
uv sync

# whole pipeline (harvest → download → parse → index → graph)
uv run mylaw build-all --limit 40

# retrieval only — fully local, no API key
uv run mylaw search "Can a company pay a director for loss of office?"
uv run mylaw search "section 17A corporate liability" --show-text

# what the corpus considers load-bearing
uv run mylaw importance --act 777

# grounded answer (needs an API key: DEEPSEEK_API_KEY, or OPENAI_API_KEY + OPENAI_BASE_URL)
export DEEPSEEK_API_KEY=sk-...
uv run mylaw ask "Must an employer pay for work on a rest day?"

# web UI: answers with clickable citations, each opening the highlighted PDF page
uv run mylaw serve            # http://127.0.0.1:8000

# stage-by-stage ablation over the gold set
uv run mylaw evaluate
```

## Evaluation

`mylaw evaluate` runs 21 hand-labelled questions (including one Malay-language
restatement and one identifier-style query) through six pipeline configurations,
each adding one stage, so the delta between adjacent rows *is* that stage's
contribution.

Labels were written by reading the parsed section text, not generated by a
model — a model-labelled gold set measures agreement with the labeller, which is
the quantity under test.

`Support@k` is reported separately from `Recall@k`: it measures the qualifying
and defining provisions (the s. 132 to a retrieved s. 131), which is the
specific thing graph expansion is meant to buy. Folding it into a headline
number would hide whether it works.

### Results (21 questions, k=10)

| Pipeline | Hit@1 | Hit@5 | MRR | Recall@10 | nDCG@10 | Support@10 | ms/query |
|---|---|---|---|---|---|---|---|
| bm25 only | 0.24 | 0.57 | 0.375 | 0.64 | 0.407 | 0.36 | 19 |
| dense only | 0.29 | 0.57 | 0.401 | 0.62 | 0.416 | 0.32 | 651 |
| hybrid (RRF) | 0.48 | 0.57 | 0.512 | 0.57 | 0.460 | 0.36 | 60 |
| + rerank | 0.48 | **0.71** | 0.549 | **0.71** | 0.571 | 0.57 | 9350 |
| + graph | 0.48 | **0.71** | 0.554 | **0.71** | 0.574 | **0.61** | 8724 |
| + authority (**full**) | **0.52** | 0.67 | **0.592** | **0.71** | **0.605** | **0.61** | 9032 |

Reading this honestly:

- **Hybrid beats either half** on MRR (0.512 vs 0.401/0.375) and lifts Hit@1
  from 0.24/0.29 to 0.48, and the two halves fail differently — that is the
  argument for fusing rather than picking. Note hybrid's Recall@10 (0.57) is
  *worse* than either half: RRF promotes documents both systems agree on, which
  sharpens the top of the list and costs coverage at the bottom. Reranking
  recovers it, because it rescores the full 40-candidate fused set rather than
  the truncated top 10.
- **Reranking is the single biggest lever** on the metrics that matter for
  reading an answer (Hit@5 0.57 → 0.71, nDCG +0.11, Support@10 0.36 → 0.57) and
  also by far the most expensive — ~9s of the ~9s query. Everything before it
  costs under 60ms. If this needed to be interactive, that is the line item to
  attack (ONNX/quantisation, or a smaller cross-encoder for English-only
  queries).
- **Graph expansion moves only the column it was built for**: Support@10
  0.57 → 0.61, with Hit@1 and Recall unchanged and MRR essentially flat. That
  is the correct shape of result, not a disappointing one — expansion appends
  provisions *below* the direct hits by construction, so it cannot and should
  not move top-rank metrics. Had it moved Hit@1, it would be displacing answers.
- **The authority prior** adds +0.04 MRR and one more Hit@1 for no measurable
  cost. It also drops Hit@5 from 0.71 to 0.67 — pulling hub sections up
  displaces a gold answer out of the top 5 on one question. A real trade, and
  visible only because the metrics are reported separately rather than rolled
  into one score.

Nothing here is a large sample. 21 questions is enough to rank configurations
and to catch a stage that does nothing; it is not enough for a confident effect
size on any single number. Two of these rows moved by one question.

**On an earlier version of this table.** A previous run reported MRR 0.617 and
Support@10 0.68. Those numbers came from a corpus in which every section's text
ended with the *next* section's marginal note (see the parser table above). That
leak flattered exactly what Support@k measures — cross-provision matching — and
gave some sections extra keywords that happened to match: the cross-encoder
scored Companies Act s. 131 at 0.0419 with the leaked heading against 0.0345
without. Fixing the parser lowered the headline numbers and raised the
candidate-generation ones (BM25 Hit@1 0.14 → 0.24, hybrid MRR 0.477 → 0.512).
The current table is measured on a corpus that says what the statute says.

---

## Notes and limits

- **Corpus is a curated 40-Act subset** of the 887 available, clustered by legal
  domain. Clustering is deliberate: a citation graph over a random sample is a
  set of disconnected islands, because statutes cross-reference within their
  domain. `--limit 0` ingests everything.
- **Primary legislation only.** No case law, so the system cannot know how a
  provision has been construed, read down, or held unconstitutional. No
  subsidiary legislation (P.U.(A)/P.U.(B)), where much operative detail lives.
- **Point-in-time.** Each text is "as at" its AGC publication date, not today.
- **AGC texts are marked "NOT AN AUTHENTIC TEXT"** unless reprinted under s. 14
  of the Revision of Laws Act 1968. This is a research tool, not a source of
  legal advice.
- Runs entirely on CPU. Embedding the corpus takes roughly 15 minutes on this
  machine; reranking adds ~6s per query.
