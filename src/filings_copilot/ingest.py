"""PDF ingestion: extract text page by page so every chunk can cite its page."""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

_WS = re.compile(r"[ \t]+")


def clean_text(text: str) -> str:
    """Normalise whitespace and re-join words hyphenated across line breaks."""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [_WS.sub(" ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def load_pdf_pages(path: str | Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)] with 1-based page numbers, skipping empty pages."""
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append((i, text))
    return pages
