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

## Status: Milestone 1 (retrieval core) ✅

| Component | What it does |
|---|---|
| `ingest.py` | Extracts PDF text page by page and cleans hyphenation and whitespace |
| `chunking.py` | Overlapping word windows that never cross a page boundary, so citations stay exact |
| `index.py` | BM25 written from scratch with NumPy, used as the lexical baseline |
| `evaluate.py` | Recall@k and MRR against a JSONL question set |
| `cli.py` | `filings ingest`, `filings ask`, `filings eval` |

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
pytest
```

To use a real report, download any annual report PDF from a company's investor-relations page or from NSE/BSE and run `filings ingest path/to/report.pdf`.

## Evaluation

The question file is JSONL, one labelled question per line:

```json
{"question": "What was the EBITDA margin?", "doc_id": "sahyadri_fy26", "pages": [2]}
```

| Corpus | Questions | Method | Recall@1 | Recall@3 | MRR |
|---|---|---|---|---|---|
| Synthetic smoke set (5 pages) | 12 | BM25 | 1.000 | 1.000 | 1.000 |
| Real annual reports (Milestone 2) | 100+ | BM25 vs dense vs hybrid | TBD | TBD | TBD |

The smoke set is deliberately easy. It proves the pipeline works end to end. The meaningful numbers will come from real 200–400 page reports in Milestone 2.

## Findings log

**#1: Cross-document confusion and chart debris (FY26 reports: Asian Paints, Infosys, Titan; 1,147 pages).**
Asking *"What was Titan's total income in FY26?"* over all three reports returned an Asian Paints chart page as the top hit. Three causes:
annual reports rarely name themselves ("the Company"), so the company name barely helps pick the right report;
chart axis text such as `FY22 FY22 FY23 FY23 … FY26` matches any question that mentions a year;
and `Titan's` was tokenised into `titan` + `s`.
Fixes: `--doc` / `--per-doc` to scope search to one report, a low-information filter that drops chart/table debris at ingest (`--keep-noise` disables it for ablations), and possessive stripping in the tokenizer.

## Roadmap

- [x] **M1:** PDF ingestion, page-aware chunking, BM25, eval harness, CLI, tests, CI
- [ ] **M2:** 3–5 real annual reports, 100+ labelled questions, chunk-size ablation table
- [ ] **M3:** Dense embeddings + hybrid search (reciprocal rank fusion) + cross-encoder reranker, compared in one results table
- [ ] **M4:** LLM answer generation with inline citations, plus faithfulness scoring
- [ ] **M5:** FastAPI backend, web UI, Docker, live demo deployment

## Project layout

```text
src/filings_copilot/   library code
scripts/               sample-data generator
data/eval/             labelled question sets
tests/                 unit + end-to-end tests (includes a quality regression guard)
```

## License

MIT
