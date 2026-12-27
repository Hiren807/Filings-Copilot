"""Filings Copilot: cited retrieval over company annual reports."""

from .chunking import Chunk, chunk_pages
from .index import BM25Index, SearchHit
from .ingest import load_pdf_pages

__all__ = ["BM25Index", "Chunk", "SearchHit", "chunk_pages", "load_pdf_pages"]
__version__ = "0.1.0"
