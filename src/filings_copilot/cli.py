"""Command line: `filings ingest`, `filings ask`, `filings eval`."""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from .chunking import chunk_pages
from .evaluate import evaluate, load_eval
from .index import BM25Index, is_low_information
from .ingest import load_pdf_pages

DEFAULT_INDEX = Path("index.json")


def cmd_ingest(args: argparse.Namespace) -> int:
    chunks = []
    for pdf in args.pdfs:
        path = Path(pdf)
        pages = load_pdf_pages(path)
        doc_chunks = chunk_pages(pages, path.stem, args.chunk_size, args.overlap)
        kept = doc_chunks if args.keep_noise else [c for c in doc_chunks if not is_low_information(c.text)]
        dropped = len(doc_chunks) - len(kept)
        note = f" ({dropped} chart/table chunks dropped)" if dropped else ""
        print(f"{path.name}: {len(pages)} pages -> {len(kept)} chunks{note}")
        chunks.extend(kept)
    if not chunks:
        print("No text found. Scanned PDFs need OCR (planned for a later milestone).", file=sys.stderr)
        return 1
    BM25Index(chunks).save(args.index)
    print(f"Saved index with {len(chunks)} chunks to {args.index}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    index = BM25Index.load(args.index)
    try:
        hits = index.search(args.question, k=args.k, doc_id=args.doc)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if not hits:
        print("No matching passages.")
        return 0
    for i, h in enumerate(hits, 1):
        print(f"[{i}] {h.chunk.doc_id}, page {h.chunk.page}  (score {h.score:.2f})")
        print(textwrap.indent(textwrap.fill(h.chunk.text, 96), "    "), end="\n\n")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    report = evaluate(BM25Index.load(args.index), load_eval(args.qa), per_doc=args.per_doc)
    print(report.to_markdown())
    if report.misses:
        print(f"\nMissed ({len(report.misses)}):")
        for q in report.misses:
            print(f"  - {q}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="filings", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="Build an index from one or more PDFs")
    ing.add_argument("pdfs", nargs="+")
    ing.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ing.add_argument("--chunk-size", type=int, default=120)
    ing.add_argument("--overlap", type=int, default=30)
    ing.add_argument(
        "--keep-noise", action="store_true", help="Keep chart/table debris chunks (for ablations)"
    )
    ing.set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask", help="Retrieve cited passages for a question")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=3)
    ask.add_argument("--doc", help="Search only this document, e.g. titan_fy26")
    ask.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", help="Score retrieval against a labelled JSONL question set")
    ev.add_argument("qa", type=Path)
    ev.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ev.add_argument(
        "--per-doc", action="store_true", help="Search only each question's own document"
    )
    ev.set_defaults(func=cmd_eval)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
