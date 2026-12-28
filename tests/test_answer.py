from filings_copilot.answer import (
    NOT_FOUND,
    ExtractiveAnswerer,
    LLMAnswerer,
    answer_is_correct,
    build_prompt,
    cited_pages,
)
from filings_copilot.chunking import Chunk
from filings_copilot.cli import main
from filings_copilot.index import SearchHit

HITS = [
    SearchHit(Chunk("d:p9:c0", "d", 9, "Our retail network grew. We had 3,603 stores across India."), 2.0),
    SearchHit(Chunk("d:p4:c0", "d", 4, "CSR spend was Rs 90 crore this year."), 1.0),
]


def test_answer_correctness_handles_indian_number_format():
    assert answer_is_correct("Revenue was ₹178,650 crore [p.2]", "Rs 1,78,650 crore")
    assert answer_is_correct("Watches earned Rs 5,267 crore [p.42]", "Rs 5,267 crore, up about 14%")
    assert answer_is_correct("A buyback of 18,000 crore [p.61]", "Rs 18,000 crore at Rs 1,800 per share")
    assert not answer_is_correct("Revenue was ₹1,70,000 crore", "Rs 1,78,650 crore")
    assert answer_is_correct("It was built in Fujairah, UAE [p.9]", "Fujairah, UAE")


def test_cited_pages_parsing():
    assert cited_pages("A [p.9] and B [p 14] and [P.9]") == [9, 14]


def test_extractive_picks_sentence_and_cites_its_page():
    a = ExtractiveAnswerer().answer("How many stores are there?", HITS)
    assert "3,603" in a.text and a.cited_pages == [9]
    assert not ExtractiveAnswerer().answer("zebra migration", HITS).found


def test_llm_answerer_uses_prompt_and_parses_citations():
    seen = {}

    def fake_llm(prompt):
        seen["prompt"] = prompt
        return "Titan had 3,603 stores [p.9]."

    a = LLMAnswerer(fake_llm).answer("How many stores?", HITS)
    assert a.cited_pages == [9] and a.found
    assert "[p.9]" in seen["prompt"] and NOT_FOUND in seen["prompt"]
    assert "[p.4] CSR" in build_prompt("q", HITS)
    assert not LLMAnswerer(lambda p: NOT_FOUND).answer("q", HITS).found


def test_cli_answer(sample_pdf, tmp_path, capsys):
    idx = tmp_path / "i.json"
    main(["ingest", str(sample_pdf), "--index", str(idx), "--chunk-size", "40", "--overlap", "10"])
    assert main(["answer", "What dividend per share did the Board recommend?", "--index", str(idx)]) == 0
    out = capsys.readouterr().out
    assert "4.50" in out and "[p.1]" in out and "Sources:" in out
