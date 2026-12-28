# Filings Copilot

![CI](https://github.com/Hiren807/Filings-Copilot/actions/workflows/ci.yml/badge.svg)

Ask questions of Indian company annual reports and get answers **with page-level citations**, backed by an evaluation harness that measures retrieval quality instead of guessing at it.

```text
$ filings ask "How was capex funded?" -k 1
[1] sahyadri_fy26, page 3  (score 2.41)
    averaged 71 percent. Capital expenditure for the year was Rs 265 crore, funded entirely
    through internal accruals.
```

## Why this project

Most "chat with your PDF" demos never ask whether the retrieved passages are actually right. This project treats retrieval as something to measure: every change to chunking, embeddings or ranking gets scored against a hand-labelled question set, and CI fails if quality drops.

## Components

| Component | What it does |
|---|---|
| `ingest.py` | Extracts PDF text page by page and cleans hyphenation and whitespace |
| `chunking.py` | Overlapping word windows that never cross a page boundary, so citations stay exact |
| `index.py` | BM25 written from scratch with NumPy, used as the lexical baseline |
| `dense.py` | Embedding retrieval (default `BAAI/bge-small-en-v1.5`) with a fingerprinted embedding cache |
| `hybrid.py` | Reciprocal rank fusion of BM25 and dense rankings |
| `evaluate.py` | Recall@k and MRR against a JSONL question set, for any retriever |
| `answer.py` | Cited answers: an extractive baseline and an LLM answerer (Anthropic API or local Ollama) that must cite `[p.N]` or say "not found" |
| `cli.py` | `filings ingest`, `filings ask`, `filings eval`, each with `--method bm25\|dense\|hybrid` |

## Quickstart

```bash
git clone https://github.com/Hiren807/Filings-Copilot && cd filings-copilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python scripts/make_sample_report.py data/sample/sahyadri_fy26.pdf   # fictional demo report
filings ingest data/sample/sahyadri_fy26.pdf --chunk-size 40 --overlap 10
filings ask "What dividend did the board recommend?"
filings ask "What was the EBITDA margin?" --doc sahyadri_fy26   # search one report only
filings eval data/eval/sample_qa.jsonl                          # add --per-doc to scope each question

# Dense and hybrid retrieval (optional, downloads a ~130 MB model on first use)
pip install -e ".[dense]"
filings ask "How much was spent on CSR?" --method hybrid --doc sahyadri_fy26

# Cited answers
filings answer "What dividend did the board recommend?"                      # extractive, offline
ANTHROPIC_API_KEY=... filings answer "What was EBITDA?" --answerer anthropic   # or --answerer ollama
pytest
```

To use a real report, download any annual report PDF from a company's investor-relations page or from NSE/BSE and run `filings ingest path/to/report.pdf`.

## Evaluation

The question file is JSONL, one labelled question per line:

```json
{"question": "What was the EBITDA margin?", "doc_id": "sahyadri_fy26", "pages": [2]}
```

### Results

| Corpus | Questions | Method | Recall@1 | Recall@5 | MRR |
|---|---|---|---|---|---|
| Synthetic smoke set (5 pages) | 12 | BM25 | 1.000 | 1.000 | 1.000 |
| **FY26 reports: Asian Paints, Infosys, Titan (1,149 pages)** | **39** | **BM25, 200-word chunks, one report** | **0.462** | **0.718** | **0.559** |
| Same | 39 | BM25, searching all three reports | 0.333 | 0.667 | 0.458 |
| Same | 39 | Dense (bge-small), 120-word chunks, one report | 0.436 | 0.744 | 0.552 |
| Same | 39 | **Hybrid BM25 + dense (RRF), 120-word chunks, one report** | **0.538** | **0.872** | **0.652** |

Full ablations: BM25 in [`data/eval/results_fy26.md`](data/eval/results_fy26.md), BM25 vs dense vs hybrid with per-question ranks in [`data/eval/results_m3.md`](data/eval/results_m3.md).

### How the real question set was built

[`data/eval/fy26_spec.jsonl`](data/eval/fy26_spec.jsonl) holds 39 questions (13 per company) with the answer and a regex that locates it in the report. [`scripts/label_eval.py`](scripts/label_eval.py) marks **every** page where the answer appears as correct, so a figure repeated in the highlights, the MD&A and the financial statements counts wherever retrieval finds it. Matches were spot-checked by hand, and two patterns were tightened (e.g. `2,249` matched a headcount *and* an unrelated investments balance). Patterns that matched more than 12 pages were rejected as too vague to test anything.

The PDFs are not committed (copyright and size). To reproduce, download the three FY 2025-26 annual reports from the companies' investor-relations pages into `data/raw/` as `asianpaints_fy26.pdf`, `infosys_fy26.pdf` and `titan_fy26.pdf`, then run:

```bash
python scripts/label_eval.py data/eval/fy26_spec.jsonl data/raw data/eval/fy26_qa.jsonl
python scripts/run_experiments.py data/raw data/eval/fy26_qa.jsonl
python scripts/compare_retrievers.py data/raw data/eval/fy26_qa.jsonl   # needs the [dense] extra
```

## Findings log

**#1: Cross-document confusion and chart debris (FY26 reports: Asian Paints, Infosys, Titan; 1,149 pages).**
Asking *"What was Titan's total income in FY26?"* over all three reports returned an Asian Paints chart page as the top hit. Three causes:
annual reports rarely name themselves ("the Company"), so the company name barely helps pick the right report;
chart axis text such as `FY22 FY22 FY23 FY23 … FY26` matches any question that mentions a year;
and `Titan's` was tokenised into `titan` + `s`.
Fixes: `--doc` / `--per-doc` to scope search to one report, a low-information filter that drops chart/table debris at ingest (`--keep-noise` disables it for ablations), and possessive stripping in the tokenizer.

**#2: First measured baseline (39 questions, 16 configurations).**
- **Scoping to one report is the biggest win:** MRR rises from 0.458 to 0.559 at 200-word chunks. A real UI should ask "which company?" before searching.
- **The chart filter had no measurable effect.** It removes under 1% of chunks and not a single score changed. It was built in response to one bad query, which shows why a single example is not an evaluation.
- **Chunk size matters less than expected:** 80–200 words perform similarly; 40 words is clearly worst (Recall@5 0.641 vs 0.692–0.744).
- **Why the 11 remaining misses fail:**
  1. *Vocabulary mismatch:* "corporate social responsibility" never matches the "CSR Spend" figure; BM25 has no idea they mean the same thing.
  2. *Headline numbers live in infographics:* "3,603 Number of Stores" or "3,28,594 Employees" is a few words, out-scored by narrative pages that repeat "stores" or "employees" many times.
  3. *Generic terms:* "free cash flow" lands on dividend-policy pages that also define free cash flow.

  Failure 1 is exactly what dense embeddings fix, and failure 2 is what a reranker fixes, which sets up M3.

**#3: Dense and hybrid retrieval (M3).**
- **Hybrid wins clearly:** at 120-word chunks scoped to one report, Recall@5 rises from 0.744 (BM25) to **0.872** and MRR from 0.539 to **0.652**. Only 5 of 39 questions now miss the top 5, down from 10.
- **The two methods fail on different questions**, which is why fusion works. Dense fixed 6 BM25 misses (e.g. "How many employees does Infosys have?" went from rank 10 to 1; Watches income from 10 to 2) but lost 7 BM25 hits, mostly exact figures such as EPS, EBITDA and large-deal TCV, where keyword matching on numbers is hard to beat.
- **Dense prefers smaller chunks:** at 200 words it falls behind BM25 (MRR 0.488 vs 0.570). Long chunks of number-heavy tables blur into one embedding, and many exceed what the model reads well. Hybrid inherits the drop (0.518), so the default should be 120 words for dense and hybrid.
- **Still unsolved:** "CSR" questions for Titan and Asian Paints, Titan's store count, and Asian Paints' free cash flow. The answers sit in infographic fragments; that is the target for the reranker (M3.5).
- *Cost note:* embedding ~11,000 chunks with bge-small took hours on a laptop CPU; embeddings are cached, so this is paid once.
- *Reproducibility note:* BM25 at 200 words scored MRR 0.570 here vs 0.559 in M2, because a different pypdf version split the text into 4,168 vs 4,178 chunks. Pinning dependency versions is on the list.

**#4: Answers, not just pages (M4, extractive baseline).**
Scored end to end with [`scripts/eval_answers.py`](scripts/eval_answers.py): an answer counts as *grounded* only if it contains the gold figure **and** cites a page that really contains it.

| Retrieval | Answerer | Gold page retrieved | Answer accuracy | Citation accuracy | Grounded | Abstained |
|---|---|---|---|---|---|---|
| BM25, 120 words, top-5 | Extractive (best sentence) | 0.744 | 0.513 | 0.615 | 0.513 | 0.000 |
| Hybrid, 120 words, top-5 | LLM | TBD | TBD | TBD | TBD | TBD |

The extractive baseline needs no model and answers half the questions correctly with a correct citation. But it **never abstains**: the other half are confident wrong answers. An LLM answerer is instructed to say "not found" instead, so the target is higher grounded accuracy *and* fewer wrong answers.

## Roadmap

- [x] **M1:** PDF ingestion, page-aware chunking, BM25, eval harness, CLI, tests, CI
- [x] **M2:** 3 real annual reports (1,149 pages), 39 labelled questions, reproducible labelling, 16-configuration ablation
- [ ] **M2.5:** Grow to 100+ questions, add harder multi-hop and table questions
- [x] **M3:** Dense embeddings + hybrid search (reciprocal rank fusion): Recall@5 0.744 → 0.872, MRR 0.539 → 0.652
- [ ] **M3.5:** Cross-encoder reranker over the hybrid top 50
- [ ] **M4:** Cited answer generation scored for accuracy, citation accuracy and abstention *(extractive baseline done; LLM run pending)*
- [ ] **M5:** FastAPI backend, web UI, Docker, live demo deployment

## Project layout

```text
src/filings_copilot/   library code
scripts/               sample-data generator, labelling and experiment scripts
data/eval/             question specs, labelled question sets, results
data/raw/              your downloaded PDFs (gitignored)
tests/                 unit + end-to-end tests (includes a quality regression guard)
```

## License

MIT
