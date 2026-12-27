"""Retrieval evaluation: recall@k and MRR against a hand-labelled question set.

The eval file is JSONL, one question per line:
    {"question": "...", "doc_id": "acme_fy25", "pages": [12, 13]}
A retrieval counts as relevant when a returned chunk comes from one of the
labelled pages of the labelled document.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .hybrid import Retriever


@dataclass(frozen=True)
class EvalItem:
    question: str
    doc_id: str
    pages: frozenset[int]


@dataclass
class EvalReport:
    n: int
    recall_at: dict[int, float]
    mrr: float
    misses: list[str]

    def to_markdown(self) -> str:
        head = "| Metric | Value |\n|---|---|\n"
        rows = [f"| Recall@{k} | {v:.3f} |" for k, v in sorted(self.recall_at.items())]
        rows.append(f"| MRR | {self.mrr:.3f} |")
        rows.append(f"| Questions | {self.n} |")
        return head + "\n".join(rows)


def load_eval(path: str | Path) -> list[EvalItem]:
    items = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("pages"):
            raise ValueError(f"line {line_no}: 'pages' must be a non-empty list")
        items.append(EvalItem(row["question"], row["doc_id"], frozenset(row["pages"])))
    if not items:
        raise ValueError("eval file is empty")
    return items


def evaluate(
    index: Retriever,
    items: list[EvalItem],
    ks: tuple[int, ...] = (1, 3, 5),
    per_doc: bool = False,
) -> EvalReport:
    """Score retrieval. With per_doc=True each question searches only its own
    document, which mirrors a UI where the user picks the company first."""
    max_k = max(ks)
    hits_at = {k: 0 for k in ks}
    rr_total = 0.0
    misses: list[str] = []
    for item in items:
        results = index.search(item.question, k=max_k, doc_id=item.doc_id if per_doc else None)
        rank = next(
            (
                i
                for i, h in enumerate(results, 1)
                if h.chunk.doc_id == item.doc_id and h.chunk.page in item.pages
            ),
            None,
        )
        if rank is None:
            misses.append(item.question)
            continue
        rr_total += 1 / rank
        for k in ks:
            if rank <= k:
                hits_at[k] += 1
    n = len(items)
    return EvalReport(n, {k: hits_at[k] / n for k in ks}, rr_total / n, misses)
