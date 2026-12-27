"""Turn an eval spec into a labelled question set by locating answer pages.

Each spec line has a question, doc_id, answer and a regex `pattern` that
identifies the answer in the report text. Every page whose text matches the
pattern becomes a gold page, so a figure repeated in the highlights, the MD&A
and the financial statements is credited wherever retrieval finds it.

Usage:
    python scripts/label_eval.py data/eval/fy26_spec.jsonl data/raw data/eval/fy26_qa.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from filings_copilot.ingest import load_pdf_pages

MAX_PAGES = 12  # a pattern matching more pages than this is too vague to be useful


def main(spec_path: str, pdf_dir: str, out_path: str) -> int:
    specs = [json.loads(line) for line in Path(spec_path).read_text().splitlines() if line.strip()]
    cache: dict[str, list[tuple[int, str]]] = {}
    rows, problems = [], []
    for s in specs:
        doc = s["doc_id"]
        if doc not in cache:
            cache[doc] = load_pdf_pages(Path(pdf_dir) / f"{doc}.pdf")
        rx = re.compile(s["pattern"], re.IGNORECASE | re.DOTALL)
        pages = [p for p, text in cache[doc] if rx.search(" ".join(text.split()))]
        if not pages or len(pages) > MAX_PAGES:
            problems.append(f"{len(pages):>3} pages  {doc}: {s['question']}")
            continue
        rows.append({"question": s["question"], "doc_id": doc, "pages": pages, "answer": s["answer"]})
        print(f"{doc:<17} pages {pages!s:<28} {s['question']}")
    Path(out_path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"\nWrote {len(rows)} labelled questions to {out_path}")
    for p in problems:
        print("SKIPPED", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:4]))
