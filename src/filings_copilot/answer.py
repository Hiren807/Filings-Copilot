"""Answer generation with page citations.

Two answerers share one interface, answer(question, hits) -> Answer:
- ExtractiveAnswerer: no model, picks the best-matching sentence. A free,
  offline baseline that every LLM answerer has to beat.
- LLMAnswerer: sends the retrieved passages to an LLM that must cite pages as
  [p.N] and must say "not found" rather than guess. Works with the Anthropic API
  (ANTHROPIC_API_KEY) or a local Ollama model; uses only the standard library.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .index import SearchHit, tokenize

NOT_FOUND = "Not found in the retrieved passages."
_CITE = re.compile(r"\[p\.?\s*(\d+)\]", re.IGNORECASE)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9₹`])")
_NUM = re.compile(r"\d[\d,]*\.?\d*")


@dataclass
class Answer:
    text: str
    cited_pages: list[int] = field(default_factory=list)
    retrieved_pages: list[int] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return not self.text.startswith("Not found")


def cited_pages(text: str) -> list[int]:
    return sorted({int(m) for m in _CITE.findall(text)})


class ExtractiveAnswerer:
    """Returns the sentence that best matches the question, preferring ones with figures."""

    def answer(self, question: str, hits: Sequence[SearchHit]) -> Answer:
        q = set(tokenize(question))
        best, best_score = None, 0.0
        for rank, h in enumerate(hits):
            for sent in _SENT.split(h.chunk.text):
                overlap = len(q & set(tokenize(sent)))
                if not overlap:
                    continue
                score = overlap + 0.5 * bool(_NUM.search(sent)) - 0.1 * rank
                if score > best_score:
                    best, best_score = (sent.strip()[:300], h.chunk.page), score
        pages = [h.chunk.page for h in hits]
        if best is None:
            return Answer(NOT_FOUND, [], pages)
        text, page = best
        return Answer(f"{text} [p.{page}]", [page], pages)


PROMPT = """You answer questions about a company's annual report using ONLY the passages below.
Rules:
- Answer in one or two sentences and include the exact figure with its unit.
- After every fact, cite the page it came from as [p.N], using the page numbers shown.
- If the passages do not contain the answer, reply exactly: {not_found}

Passages:
{passages}

Question: {question}
Answer:"""


def build_prompt(question: str, hits: Sequence[SearchHit]) -> str:
    passages = "\n\n".join(f"[p.{h.chunk.page}] {h.chunk.text}" for h in hits)
    return PROMPT.format(not_found=NOT_FOUND, passages=passages, question=question)


Completion = Callable[[str], str]


def anthropic_completion(model: str = "claude-haiku-5-5") -> Completion:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("Set ANTHROPIC_API_KEY to use the Anthropic backend")

    def complete(prompt: str) -> str:
        body = {"model": model, "max_tokens": 300, "temperature": 0,
                "messages": [{"role": "user", "content": prompt}]}
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
            headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)["content"][0]["text"].strip()

    return complete


def ollama_completion(model: str = "qwen2.5:3b", host: str = "http://localhost:11434") -> Completion:
    def complete(prompt: str) -> str:
        body = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}}
        req = urllib.request.Request(f"{host}/api/generate", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["response"].strip()

    return complete


class LLMAnswerer:
    def __init__(self, complete: Completion):
        self.complete = complete

    def answer(self, question: str, hits: Sequence[SearchHit]) -> Answer:
        pages = [h.chunk.page for h in hits]
        if not hits:
            return Answer(NOT_FOUND, [], pages)
        text = self.complete(build_prompt(question, hits))
        return Answer(text, cited_pages(text), pages)


# --- answer evaluation -------------------------------------------------------

def _numbers(s: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(s)}


def answer_is_correct(generated: str, gold: str) -> bool:
    """Correct if every figure in the gold answer's main clause appears in the
    generated answer (commas ignored, so 1,78,650 == 178,650). Non-numeric gold
    answers (e.g. a place) need all their words present."""
    main = re.split(r"\(|;| up | at |, ", gold, maxsplit=1)[0] if _numbers(gold) else gold
    nums = _numbers(main)
    if nums:
        return nums <= _numbers(generated)
    return set(tokenize(gold)) <= set(tokenize(generated))
