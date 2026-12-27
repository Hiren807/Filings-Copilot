import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory) -> Path:
    spec = importlib.util.spec_from_file_location("mk", ROOT / "scripts" / "make_sample_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("pdf") / "sahyadri_fy26.pdf"
    mod.build(out)
    return out


@pytest.fixture(scope="session")
def eval_path() -> Path:
    return ROOT / "data" / "eval" / "sample_qa.jsonl"
