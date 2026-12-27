"""Dense and hybrid retrieval, tested with a deterministic fake encoder so the
tests run in CI without downloading any model."""

import numpy as np
import pytest

from filings_copilot.chunking import Chunk
from filings_copilot.dense import DenseIndex
from filings_copilot.hybrid import HybridRetriever, reciprocal_rank_fusion
from filings_copilot.index import BM25Index, SearchHit

# A tiny "semantic" space: synonyms share a dimension, which is exactly what a
# real embedding model learns and BM25 cannot.
CONCEPTS = {
    "csr": 0, "social": 0, "responsibility": 0,
    "revenue": 1, "income": 1, "sales": 1,
    "staff": 2, "employees": 2, "headcount": 2,
    "dividend": 3, "payout": 3,
}


def fake_encode(texts):
    out = np.zeros((len(texts), 4), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().replace("?", "").split():
            if w in CONCEPTS:
                out[i, CONCEPTS[w]] += 1
    return out


CHUNKS = [
    Chunk("a:p1:c0", "a", 1, "CSR spend was 90 crore"),
    Chunk("a:p2:c0", "a", 2, "Total income grew 30 percent"),
    Chunk("a:p3:c0", "a", 3, "The company has 8353 employees"),
    Chunk("b:p7:c0", "b", 7, "Revenue rose to a record level"),
]


def test_dense_matches_synonyms_that_bm25_misses():
    question = "How much was spent on social responsibility?"
    assert BM25Index(CHUNKS).search(question) == []  # no shared words
    hits = DenseIndex(CHUNKS, fake_encode, encode_passages=fake_encode).search(question, k=1)
    assert hits[0].chunk.page == 1


def test_dense_doc_filter_and_unknown_doc():
    dense = DenseIndex(CHUNKS, fake_encode, encode_passages=fake_encode)
    assert {h.chunk.doc_id for h in dense.search("sales", k=5, doc_id="b")} == {"b"}
    with pytest.raises(ValueError):
        dense.search("sales", doc_id="zzz")


def test_embedding_cache_is_reused_and_invalidated(tmp_path):
    calls = []

    def counting_encode(texts):
        calls.append(len(texts))
        return fake_encode(texts)

    path = tmp_path / "emb.npz"
    _, cached = DenseIndex.build_cached(CHUNKS, path, "m", counting_encode, fake_encode)
    assert not cached and calls == [4]
    _, cached = DenseIndex.build_cached(CHUNKS, path, "m", counting_encode, fake_encode)
    assert cached and calls == [4]  # no re-embedding
    _, cached = DenseIndex.build_cached(CHUNKS[:3], path, "m", counting_encode, fake_encode)
    assert not cached  # different chunks -> recompute
    _, cached = DenseIndex.build_cached(CHUNKS[:3], path, "other-model", counting_encode, fake_encode)
    assert not cached  # different model -> recompute


def test_rrf_rewards_agreement_between_rankings():
    c = {cid: Chunk(cid, "d", i, cid) for i, cid in enumerate("xyz")}
    h = lambda cid: SearchHit(c[cid], 0.0)
    fused = reciprocal_rank_fusion([[h("x"), h("y")], [h("y"), h("z")]], k=60, top=3)
    assert [f.chunk.chunk_id for f in fused] == ["y", "x", "z"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_hybrid_finds_answers_from_either_retriever():
    bm25 = BM25Index(CHUNKS)
    dense = DenseIndex(CHUNKS, fake_encode, encode_passages=fake_encode)
    hybrid = HybridRetriever([bm25, dense])
    assert hybrid.search("social responsibility", k=1)[0].chunk.page == 1  # via dense
    assert hybrid.search("8353", k=1)[0].chunk.page == 3  # exact number, via BM25
    assert {h.chunk.doc_id for h in hybrid.search("revenue", k=5, doc_id="a")} == {"a"}


def test_cli_dense_and_hybrid_with_fake_encoder(sample_pdf, eval_path, tmp_path, monkeypatch, capsys):
    import filings_copilot.dense as dense_mod
    from filings_copilot.cli import main

    def fake_hashing_encoders(model_name):
        def enc(texts):
            out = np.zeros((len(texts), 256), dtype=np.float32)
            for i, t in enumerate(texts):
                for w in t.lower().split():
                    out[i, hash(w.strip("?.,")) % 256] += 1
            return out

        return enc, enc

    monkeypatch.setattr(dense_mod, "load_encoders", fake_hashing_encoders)
    idx = tmp_path / "index.json"
    assert main(["ingest", str(sample_pdf), "--index", str(idx), "--chunk-size", "40", "--overlap", "10"]) == 0
    for method in ("dense", "hybrid"):
        assert main(["eval", str(eval_path), "--index", str(idx), "--method", method]) == 0
        assert "Recall@3" in capsys.readouterr().out
    assert any(p.suffix == ".npz" for p in tmp_path.iterdir())  # embeddings were cached
