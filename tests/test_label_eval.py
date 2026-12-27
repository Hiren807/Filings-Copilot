import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_labeller_writes_matches_and_reports_unmatched_patterns(sample_pdf, tmp_path):
    pdf_dir = sample_pdf.parent
    spec = tmp_path / "spec.jsonl"
    spec.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"doc_id": "sahyadri_fy26", "question": "Dividend?", "answer": "Rs 4.50", "pattern": "4\\.50"},
                {"doc_id": "sahyadri_fy26", "question": "Missing?", "answer": "-", "pattern": "zzzz"},
            ]
        )
    )
    out = tmp_path / "qa.jsonl"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "label_eval.py"), str(spec), str(pdf_dir), str(out)],
        capture_output=True,
        check=False,
        text=True,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows == [{"question": "Dividend?", "doc_id": "sahyadri_fy26", "pages": [1], "answer": "Rs 4.50"}]
    assert proc.returncode == 1  # the unmatched pattern is reported, not silently written
    assert "SKIPPED" in proc.stdout
