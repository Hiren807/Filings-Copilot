"""Retrieval ablations: chunk size x chart-debris filter x search scope.

Usage:
    python scripts/run_experiments.py data/raw data/eval/fy26_qa.jsonl > results.md
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from filings_copilot.chunking import chunk_pages
from filings_copilot.evaluate import evaluate, load_eval
from filings_copilot.index import BM25Index, is_low_information
from filings_copilot.ingest import load_pdf_pages

CHUNK_SIZES = [40, 80, 120, 200]
OVERLAP_RATIO = 0.25


def main(pdf_dir: str, qa_path: str) -> int:
    items = load_eval(qa_path)
    docs = sorted({i.doc_id for i in items})
    t0 = time.time()
    pages = {d: load_pdf_pages(Path(pdf_dir) / f"{d}.pdf") for d in docs}
    print(f"<!-- parsed {len(docs)} reports in {time.time() - t0:.0f}s -->", file=sys.stderr)

    header = "| Chunk size | Chart filter | Scope | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR |"
    print(f"Questions: {len(items)} over {', '.join(docs)}\n")
    print(header)
    print("|---|---|---|---|---|---|---|---|")
    best = None
    for size in CHUNK_SIZES:
        overlap = int(size * OVERLAP_RATIO)
        raw = [c for d in docs for c in chunk_pages(pages[d], d, size, overlap)]
        for filtered in (False, True):
            chunks = [c for c in raw if not is_low_information(c.text)] if filtered else raw
            index = BM25Index(chunks)
            for per_doc in (False, True):
                r = evaluate(index, items, per_doc=per_doc)
                row = (
                    f"| {size} | {'on' if filtered else 'off'} | {'one report' if per_doc else 'all reports'} "
                    f"| {len(chunks):,} | {r.recall_at[1]:.3f} | {r.recall_at[3]:.3f} | {r.recall_at[5]:.3f} "
                    f"| {r.mrr:.3f} |"
                )
                print(row, flush=True)
                if best is None or r.mrr > best[0].mrr:
                    best = (r, size, filtered, per_doc)
    r, size, filtered, per_doc = best
    print(f"\nBest MRR {r.mrr:.3f}: chunk size {size}, filter {'on' if filtered else 'off'}, "
          f"{'one report' if per_doc else 'all reports'}.")
    print(f"\nMissed at k=5 by the best configuration ({len(r.misses)}):")
    for q in r.misses:
        print(f"- {q}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:3]))
