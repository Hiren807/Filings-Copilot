"""End-to-end answer evaluation: retrieve, answer, then score the answer and its citations.

Metrics (per question, averaged):
- Answer accuracy: every figure in the gold answer appears in the generated answer.
- Citation accuracy: the answer cites at least one page that truly contains the answer.
- Grounded: answer is correct AND cites a correct page (the number users can trust).
- Abstained: the answerer said "not found" instead of guessing.

Usage:
    python scripts/eval_answers.py data/raw data/eval/fy26_qa.jsonl --method bm25 --answerer extractive
    ANTHROPIC_API_KEY=... python scripts/eval_answers.py data/raw data/eval/fy26_qa.jsonl \
        --method hybrid --answerer anthropic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from filings_copilot.answer import (
    ExtractiveAnswerer,
    LLMAnswerer,
    answer_is_correct,
    anthropic_completion,
    ollama_completion,
)
from filings_copilot.chunking import chunk_pages
from filings_copilot.hybrid import HybridRetriever
from filings_copilot.index import BM25Index, is_low_information
from filings_copilot.ingest import load_pdf_pages


def build_retriever(chunks, method: str, pdf_dir: Path, size: int, model: str):
    bm25 = BM25Index(chunks)
    if method == "bm25":
        return bm25
    from filings_copilot.dense import DenseIndex, load_encoders

    enc_p, enc_q = load_encoders(model)
    cache = pdf_dir / "cache" / f"chunks{size}.{model.replace('/', '__')}.npz"
    dense, _ = DenseIndex.build_cached(chunks, cache, model, enc_p, enc_q)
    return dense if method == "dense" else HybridRetriever([bm25, dense])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_dir", type=Path)
    ap.add_argument("qa", type=Path)
    ap.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ap.add_argument("--answerer", choices=["extractive", "anthropic", "ollama"], default="extractive")
    ap.add_argument("--llm-model", help="Override the LLM model name")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--chunk-size", type=int, default=120)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--out", type=Path, help="Write per-question JSONL results here")
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.qa.read_text().splitlines() if line.strip()]
    docs = sorted({r["doc_id"] for r in rows})
    size = args.chunk_size
    chunks = [
        c for d in docs
        for c in chunk_pages(load_pdf_pages(args.pdf_dir / f"{d}.pdf"), d, size, size // 4)
        if not is_low_information(c.text)
    ]
    retriever = build_retriever(chunks, args.method, args.pdf_dir, size, args.embed_model)
    if args.answerer == "extractive":
        answerer = ExtractiveAnswerer()
    elif args.answerer == "anthropic":
        answerer = LLMAnswerer(anthropic_completion(*([args.llm_model] if args.llm_model else [])))
    else:
        answerer = LLMAnswerer(ollama_completion(*([args.llm_model] if args.llm_model else [])))

    results = []
    for i, r in enumerate(rows, 1):
        hits = retriever.search(r["question"], k=args.k, doc_id=r["doc_id"])
        a = answerer.answer(r["question"], hits)
        gold_pages = set(r["pages"])
        correct = a.found and answer_is_correct(a.text, r["answer"])
        cite_ok = bool(set(a.cited_pages) & gold_pages)
        results.append({
            "question": r["question"], "gold": r["answer"], "answer": a.text,
            "cited": a.cited_pages, "gold_pages": sorted(gold_pages),
            "retrieved_gold": bool(set(a.retrieved_pages) & gold_pages),
            "correct": correct, "citation_ok": cite_ok, "abstained": not a.found,
        })
        print(f"[{i}/{len(rows)}] {'OK ' if correct and cite_ok else '-- '}{r['question']}",
              file=sys.stderr, flush=True)

    n = len(results)
    def rate(key):
        return sum(x[key] for x in results) / n
    grounded = sum(x["correct"] and x["citation_ok"] for x in results) / n
    print(f"Method: {args.method}, answerer: {args.answerer}"
          f"{' (' + args.llm_model + ')' if args.llm_model else ''}, top-{args.k}, {size}-word chunks\n")
    print("| Gold page retrieved | Answer accuracy | Citation accuracy | Grounded | Abstained |")
    print("|---|---|---|---|---|")
    print(f"| {rate('retrieved_gold'):.3f} | {rate('correct'):.3f} | {rate('citation_ok'):.3f} "
          f"| {grounded:.3f} | {rate('abstained'):.3f} |")
    print("\n| Question | Gold | Answer | OK |\n|---|---|---|---|")
    for x in results:
        ans = x["answer"].replace("|", "/").replace("\n", " ")[:160]
        ok = "✓" if x["correct"] and x["citation_ok"] else ("abstain" if x["abstained"] else "✗")
        print(f"| {x['question']} | {x['gold']} | {ans} | {ok} |")
    if args.out:
        args.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
