import pytest

from filings_copilot.chunking import chunk_pages


def test_chunks_stay_within_pages_and_keep_page_numbers():
    pages = [(1, " ".join(f"a{i}" for i in range(50))), (2, "short page")]
    chunks = chunk_pages(pages, "doc", chunk_size=20, overlap=5)
    assert {c.page for c in chunks} == {1, 2}
    assert all(len(c.text.split()) <= 20 for c in chunks)
    assert chunks[-1].text == "short page"


def test_overlap_repeats_words_between_windows():
    pages = [(1, " ".join(str(i) for i in range(30)))]
    c0, c1 = chunk_pages(pages, "d", chunk_size=10, overlap=3)[:2]
    assert c0.text.split()[-3:] == c1.text.split()[:3]


def test_every_word_is_covered():
    words = [f"w{i}" for i in range(97)]
    chunks = chunk_pages([(1, " ".join(words))], "d", chunk_size=25, overlap=5)
    covered = {w for c in chunks for w in c.text.split()}
    assert covered == set(words)


def test_ids_are_unique():
    chunks = chunk_pages([(1, "x " * 300), (2, "y " * 300)], "d", chunk_size=50, overlap=10)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_bad_params_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([(1, "text")], "d", chunk_size=size, overlap=overlap)
