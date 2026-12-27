import pytest

from filings_copilot.chunking import Chunk
from filings_copilot.index import BM25Index, is_low_information, tokenize


def _idx():
    return BM25Index(
        [
            Chunk("d:p1:c0", "d", 1, "The board recommended a dividend of Rs 4.50 per share."),
            Chunk("d:p2:c0", "d", 2, "Revenue grew 18.4 percent to Rs 2,846 crore."),
            Chunk("d:p3:c0", "d", 3, "The plant at Chakan has capacity of 60,000 tonnes."),
        ]
    )


def test_tokenize_keeps_decimals_and_drops_commas_and_stopwords():
    assert tokenize("Revenue of Rs 2,846 crore grew 18.4%") == ["revenue", "rs", "2846", "crore", "grew", "18.4"]


def test_tokenize_strips_possessives_and_stray_letters():
    assert tokenize("What was Titan's income? Titan\u2019s s") == ["titan", "income", "titan"]


def test_chart_debris_is_low_information_but_prose_is_not():
    debris = "FY22 FY22 FY22 FY23 FY23 FY23 FY24 FY24 FY24 FY25 FY25 FY25 FY26 FY26 FY26 FY26 4.3%"
    prose = (
        "Revenue from operations grew 18.4 percent to Rs 2,846 crore compared with Rs 2,404 crore "
        "in the previous year while EBITDA rose to Rs 412 crore"
    )
    assert is_low_information(debris)
    assert not is_low_information(prose)


def test_doc_filter_restricts_results():
    idx = BM25Index(
        [
            Chunk("a:p1:c0", "a", 1, "total income rose sharply this year"),
            Chunk("b:p9:c0", "b", 9, "total income grew to a record level"),
        ]
    )
    assert {h.chunk.doc_id for h in idx.search("total income", doc_id="b")} == {"b"}
    with pytest.raises(ValueError):
        idx.search("total income", doc_id="missing")


def test_search_ranks_relevant_chunk_first():
    assert _idx().search("what dividend per share", k=1)[0].chunk.page == 1
    assert _idx().search("revenue growth", k=1)[0].chunk.page == 2


def test_unknown_terms_return_nothing():
    assert _idx().search("cryptocurrency mining") == []


def test_save_and_load_roundtrip(tmp_path):
    idx = _idx()
    path = tmp_path / "i.json"
    idx.save(path)
    loaded = BM25Index.load(path)
    assert len(loaded) == len(idx)
    assert loaded.search("Chakan plant")[0].chunk == idx.search("Chakan plant")[0].chunk


def test_empty_index_rejected():
    with pytest.raises(ValueError):
        BM25Index([])
