"""A small, dependency-light BM25 index (Okapi BM25, Robertson & Zaragoza 2009).

Implemented from scratch on purpose: it is the lexical baseline that later
milestones (dense embeddings, hybrid search, reranking) are measured against.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were", "will", "with", "what", "which", "who", "how", "this", "these", "those", "during", "our", "we"]
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens; keeps decimals like 12.5 intact; drops stopwords."""
    return [t for t in _TOKEN.findall(text.lower().replace(",", "")) if t not in STOPWORDS]


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("cannot build an index with no chunks")
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self._docs = [Counter(tokenize(c.text)) for c in self.chunks]
        self._lens = np.array([sum(d.values()) for d in self._docs], dtype=float)
        self._avgdl = float(self._lens.mean()) or 1.0
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(self._docs)
        # BM25+ style IDF that never goes negative for very common terms.
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def __len__(self) -> int:
        return len(self.chunks)

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self._docs))
        norm = self.k1 * (1 - self.b + self.b * self._lens / self._avgdl)
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self._docs], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [SearchHit(self.chunks[i], float(s[i])) for i in order if s[i] > 0]

    # Persistence: store chunks + params; rebuilding stats on load is fast.
    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "k1": self.k1,
            "b": self.b,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BM25Index:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Chunk(**c) for c in data["chunks"]], k1=data["k1"], b=data["b"])
