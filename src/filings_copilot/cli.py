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
METHODS = ("bm25", "dense", "hybrid")


def embedding_cache_path(index_path: Path, model_name: str) -> Path:
    slug = model_name.replace("/", "__")
    return index_path.with_name(f"{index_path.stem}.{slug}.npz")


def make_retriever(index_path: Path, method: str, model_name: str):
    """Build the requested retriever over the chunks stored in index_path."""
    bm25 = BM25Index.load(index_path)
    if method == "bm25":
        return bm25
    from .dense import DenseIndex, load_encoders
    from .hybrid import HybridRetriever

    encode_passages, encode_queries = load_encoders(model_name)
    dense, cached = DenseIndex.build_cached(
        bm25.chunks, embedding_cache_path(index_path, model_name), model_name,
        encode_passages, encode_queries,
    )
    if not cached:
        print(f"Embedded {len(dense)} chunks with {model_name} (cached for next time)", file=sys.stderr)
    return dense if method == "dense" else HybridRetriever([bm25, dense])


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
    index = make_retriever(args.index, args.method, args.model)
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


def cmd_answer(args: argparse.Namespace) -> int:
    from .answer import ExtractiveAnswerer, LLMAnswerer, anthropic_completion, ollama_completion

    retriever = make_retriever(args.index, args.method, args.model)
    try:
        hits = retriever.search(args.question, k=args.k, doc_id=args.doc)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if args.answerer == "extractive":
        answerer = ExtractiveAnswerer()
    else:
        backend = anthropic_completion if args.answerer == "anthropic" else ollama_completion
        answerer = LLMAnswerer(backend(args.llm_model) if args.llm_model else backend())
    a = answerer.answer(args.question, hits)
    print(textwrap.fill(a.text, 96))
    if hits:
        print("\nSources: " + ", ".join(f"{h.chunk.doc_id} p.{h.chunk.page}" for h in hits))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    index = make_retriever(args.index, args.method, args.model)
    report = evaluate(index, load_eval(args.qa), per_doc=args.per_doc)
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
    _add_method_args(ask)
    ask.set_defaults(func=cmd_ask)

    ans = sub.add_parser("answer", help="Answer a question with page citations")
    ans.add_argument("question")
    ans.add_argument("-k", type=int, default=5)
    ans.add_argument("--doc", help="Search only this document")
    ans.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ans.add_argument("--answerer", choices=["extractive", "anthropic", "ollama"], default="extractive")
    ans.add_argument("--llm-model", help="Override the LLM model name")
    _add_method_args(ans)
    ans.set_defaults(func=cmd_answer)

    ev = sub.add_parser("eval", help="Score retrieval against a labelled JSONL question set")
    ev.add_argument("qa", type=Path)
    ev.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ev.add_argument(
        "--per-doc", action="store_true", help="Search only each question's own document"
    )
    _add_method_args(ev)
    ev.set_defaults(func=cmd_eval)
    return p


def _add_method_args(parser: argparse.ArgumentParser) -> None:
    from .dense import DEFAULT_MODEL

    parser.add_argument("--method", choices=METHODS, default="bm25", help="Retrieval method")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Embedding model for dense/hybrid")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
