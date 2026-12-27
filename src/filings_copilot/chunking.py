"""Split page text into overlapping word windows that remember their source page."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def chunk_pages(
    pages: list[tuple[int, str]],
    doc_id: str,
    chunk_size: int = 120,
    overlap: int = 30,
) -> list[Chunk]:
    """Chunk each page independently so a chunk never spans two pages.

    Keeping chunks inside a page makes citations exact, which is the point of
    the project. chunk_size and overlap are measured in words.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    for page_no, text in pages:
        words = text.split()
        if not words:
            continue
        start, n = 0, 0
        while True:
            window = words[start : start + chunk_size]
            chunks.append(Chunk(f"{doc_id}:p{page_no}:c{n}", doc_id, page_no, " ".join(window)))
            if start + chunk_size >= len(words):
                break
            start += step
            n += 1
    return chunks
