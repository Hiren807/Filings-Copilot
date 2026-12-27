"""Dense (embedding) retrieval.

Each chunk is embedded once with a sentence-embedding model; a query is
embedded at search time and chunks are ranked by cosine similarity. This
targets the vocabulary-mismatch failures BM25 cannot handle, such as
"corporate social responsibility" vs "CSR".

sentence-transformers is an optional dependency: `pip install -e ".[dense]"`.
Encoders are passed in as plain callables, so the index itself has no hard
dependency on any model and can be unit-tested with a fake encoder.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .index import SearchHit

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# BGE v1.5 retrieves best when queries (not passages) carry this instruction.
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}

Encoder = Callable[[Sequence[str]], np.ndarray]


def load_encoders(model_name: str = DEFAULT_MODEL) -> tuple[Encoder, Encoder]:
    """Return (encode_passages, encode_queries) for a sentence-transformers model."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            'Dense retrieval needs sentence-transformers: pip install -e ".[dense]"'
        ) from e

    model = SentenceTransformer(model_name, device="cpu")
    prefix = QUERY_PREFIXES.get(model_name, "")

    def encode_passages(texts: Sequence[str]) -> np.ndarray:
        return model.encode(
            list(texts),
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 200,
        )

    def encode_queries(texts: Sequence[str]) -> np.ndarray:
        return model.encode(
            [prefix + t for t in texts], normalize_embeddings=True, convert_to_numpy=True
        )

    return encode_passages, encode_queries


def _fingerprint(chunks: Sequence[Chunk], model_name: str) -> str:
    h = hashlib.sha256(model_name.encode())
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.text.encode())
    return h.hexdigest()


class DenseIndex:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        encode_queries: Encoder,
        encode_passages: Encoder | None = None,
        embeddings: np.ndarray | None = None,
    ):
        if not chunks:
            raise ValueError("cannot build an index with no chunks")
        if embeddings is None:
            if encode_passages is None:
                raise ValueError("need either embeddings or encode_passages")
            embeddings = encode_passages([c.text for c in chunks])
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.shape[0] != len(chunks):
            raise ValueError(f"{embeddings.shape[0]} embeddings for {len(chunks)} chunks")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.embeddings = embeddings / np.where(norms == 0, 1, norms)
        self.chunks = list(chunks)
        self._encode_queries = encode_queries
        self._doc_ids = sorted({c.doc_id for c in self.chunks})
        self._doc_of = np.array([c.doc_id for c in self.chunks])

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def doc_ids(self) -> list[str]:
        return self._doc_ids

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[SearchHit]:
        q = np.asarray(self._encode_queries([query]), dtype=np.float32)[0]
        q = q / (np.linalg.norm(q) or 1.0)
        scores = self.embeddings @ q
        if doc_id is not None:
            if doc_id not in self._doc_ids:
                raise ValueError(f"unknown doc_id {doc_id!r}; available: {self._doc_ids}")
            scores = np.where(self._doc_of == doc_id, scores, -np.inf)
        order = np.argsort(-scores, kind="stable")[:k]
        return [SearchHit(self.chunks[i], float(scores[i])) for i in order if np.isfinite(scores[i])]

    @classmethod
    def build_cached(
        cls,
        chunks: Sequence[Chunk],
        cache_path: str | Path,
        model_name: str,
        encode_passages: Encoder,
        encode_queries: Encoder,
    ) -> tuple[DenseIndex, bool]:
        """Load embeddings from cache_path if they match these chunks and model,
        otherwise compute and save them. Returns (index, loaded_from_cache)."""
        cache_path = Path(cache_path)
        fp = _fingerprint(chunks, model_name)
        if cache_path.exists():
            data = np.load(cache_path, allow_pickle=False)
            if str(data["fingerprint"]) == fp:
                return cls(chunks, encode_queries, embeddings=data["embeddings"]), True
        index = cls(chunks, encode_queries, encode_passages=encode_passages)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, embeddings=index.embeddings, fingerprint=np.array(fp))
        return index, False
