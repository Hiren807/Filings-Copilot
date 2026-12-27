"""Compare BM25, dense and hybrid (RRF) retrieval on a labelled question set.

Usage:
    pip install -e ".[dense]"
    python scripts/compare_retrievers.py data/raw data/eval/fy26_qa.jsonl > data/eval/results_m3.md

The first run downloads the embedding model (~130 MB) and embeds every chunk;
embeddings are cached in data/raw/cache/ so later runs take seconds.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from filings_copilot.chunking import chunk_pages
from filings_copilot.dense import DEFAULT_MODEL, DenseIndex, load_encoders
from filings_copilot.evaluate import EvalItem, evaluate, load_eval
from filings_copilot.hybrid import HybridRetriever, Retriever
from filings_copilot.index import BM25Index, is_low_information
from filings_copilot.ingest import load_pdf_pages

DEPTH = 10  # ranks beyond this are shown as "-"


def first_rank(retriever: Retriever, item: EvalItem, per_doc: bool) -> int | None:
    hits = retriever.search(item.question, k=DEPTH, doc_id=item.doc_id if per_doc else None)
    for rank, h in enumerate(hits, 1):
        if h.chunk.doc_id == item.doc_id and h.chunk.page in item.pages:
            return rank
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_dir", type=Path)
    ap.add_argument("qa", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=[120, 200])
    args = ap.parse_args()

    log = lambda msg: print(msg, file=sys.stderr, flush=True)
    items = load_eval(args.qa)
    docs = sorted({i.doc_id for i in items})
    t0 = time.time()
    pages = {d: load_pdf_pages(args.pdf_dir / f"{d}.pdf") for d in docs}
    log(f"Parsed {len(docs)} reports in {time.time() - t0:.0f}s; loading {args.model} ...")
    encode_passages, encode_queries = load_encoders(args.model)

    print(f"Questions: {len(items)} over {', '.join(docs)}. Embedding model: `{args.model}`.\n")
    print("| Chunk size | Method | Scope | Recall@1 | Recall@3 | Recall@5 | MRR |")
    print("|---|---|---|---|---|---|---|")
    per_question = {}
    for size in args.chunk_sizes:
        chunks = [
            c
            for d in docs
            for c in chunk_pages(pages[d], d, size, size // 4)
            if not is_low_information(c.text)
        ]
        bm25 = BM25Index(chunks)
        t0 = time.time()
        cache = args.pdf_dir / "cache" / f"chunks{size}.{args.model.replace('/', '__')}.npz"
        dense, cached = DenseIndex.build_cached(
            chunks, cache, args.model, encode_passages, encode_queries
        )
        log(f"chunk size {size}: {len(chunks):,} chunks, embeddings "
            f"{'loaded from cache' if cached else f'computed in {time.time() - t0:.0f}s'}")
        methods = {"BM25": bm25, "Dense": dense, "Hybrid (RRF)": HybridRetriever([bm25, dense])}
        for per_doc in (False, True):
            for name, retriever in methods.items():
                r = evaluate(retriever, items, per_doc=per_doc)
                scope = "one report" if per_doc else "all reports"
                print(f"| {size} | {name} | {scope} | {r.recall_at[1]:.3f} | {r.recall_at[3]:.3f} "
                      f"| {r.recall_at[5]:.3f} | {r.mrr:.3f} |", flush=True)
        if size == max(args.chunk_sizes):
            per_question = {
                name: [first_rank(ret, it, per_doc=True) for it in items]
                for name, ret in methods.items()
            }

    size = max(args.chunk_sizes)
    names = list(per_question)
    fmt = lambda r: str(r) if r else "-"
    print(f"\n### Rank of the first correct page per question ({size}-word chunks, one report)\n")
    print("| Question | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for i, it in enumerate(items):
        print(f"| {it.question} | " + " | ".join(fmt(per_question[n][i]) for n in names) + " |")

    bm, de = per_question["BM25"], per_question["Dense"]
    in5 = lambda r: r is not None and r <= 5
    fixed = [it.question for it, b, d in zip(items, bm, de) if not in5(b) and in5(d)]
    broke = [it.question for it, b, d in zip(items, bm, de) if in5(b) and not in5(d)]
    print(f"\nTop-5 misses fixed by dense ({len(fixed)}):")
    print("\n".join(f"- {q}" for q in fixed) or "- none")
    print(f"\nTop-5 hits lost by dense ({len(broke)}):")
    print("\n".join(f"- {q}" for q in broke) or "- none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
