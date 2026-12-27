"""Hybrid retrieval with reciprocal rank fusion (Cormack et al., 2009).

RRF combines ranked lists using only ranks, not raw scores, so it can mix
BM25 scores (unbounded) with cosine similarities (-1..1) without any
calibration: score(chunk) = sum over lists of 1 / (k + rank).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .index import SearchHit


class Retriever(Protocol):
    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[SearchHit]: ...


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[SearchHit]], k: int = 60, top: int = 5
) -> list[SearchHit]:
    fused: dict[str, float] = {}
    chunk_of = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            cid = hit.chunk.chunk_id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            chunk_of[cid] = hit.chunk
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))[:top]
    return [SearchHit(chunk_of[cid], fused[cid]) for cid in order]


class HybridRetriever:
    """Fuses the top `depth` results of several retrievers with RRF."""

    def __init__(self, retrievers: Sequence[Retriever], depth: int = 50, rrf_k: int = 60):
        if not retrievers:
            raise ValueError("need at least one retriever")
        self.retrievers = list(retrievers)
        self.depth, self.rrf_k = depth, rrf_k

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[SearchHit]:
        rankings = [r.search(query, k=self.depth, doc_id=doc_id) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, k=self.rrf_k, top=k)
