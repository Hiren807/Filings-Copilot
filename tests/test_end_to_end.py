from filings_copilot.chunking import chunk_pages
from filings_copilot.cli import main
from filings_copilot.evaluate import evaluate, load_eval
from filings_copilot.index import BM25Index
from filings_copilot.ingest import load_pdf_pages


def test_pdf_pages_are_extracted_with_page_numbers(sample_pdf):
    pages = load_pdf_pages(sample_pdf)
    assert [p for p, _ in pages] == [1, 2, 3, 4, 5]
    assert "dividend" in pages[0][1].lower()


def test_baseline_retrieval_quality_does_not_regress(sample_pdf, eval_path):
    chunks = chunk_pages(load_pdf_pages(sample_pdf), "sahyadri_fy26", chunk_size=40, overlap=10)
    report = evaluate(BM25Index(chunks), load_eval(eval_path))
    # Guard-rail: if a change makes retrieval worse, CI fails.
    assert report.recall_at[3] >= 0.9
    assert report.mrr >= 0.75


def test_cli_ingest_ask_eval(sample_pdf, eval_path, tmp_path, capsys):
    idx = tmp_path / "index.json"
    assert main(["ingest", str(sample_pdf), "--index", str(idx), "--chunk-size", "40", "--overlap", "10"]) == 0
    assert main(["ask", "When did Chakan start production?", "--index", str(idx), "-k", "1"]) == 0
    assert "page 3" in capsys.readouterr().out
    assert main(["eval", str(eval_path), "--index", str(idx)]) == 0
    assert "Recall@3" in capsys.readouterr().out
