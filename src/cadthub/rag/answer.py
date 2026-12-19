"""Retrieval-augmented answers: retrieve passages from CADT Hub, let Gemini answer
only from them, with numbered citations that link back to the sources.

The API key comes from GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment
or in a .env file at the project root, and is never stored anywhere else.
Without a key, ask() still returns the retrieved passages, so the page and
the CLI degrade to "here is where the answer probably is".
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from cadthub import config
from cadthub.search import chunk_text, search

DEFAULT_MODEL = "gemini-2.5-flash"
TOP_SOURCES = 5
MAX_SOURCE_WORDS = 350
SYSTEM = """You are CADT Hub's study assistant for students at CADT (Cambodia Academy of Digital Technology).
You answer using ONLY the numbered course sources provided with each question.
Rules:
- Every factual sentence must cite its source(s) like [1] or [2][3]. Never cite a number that isn't listed.
- If the sources don't contain the answer, say exactly: "I couldn't find this in CADT Hub's materials." Then suggest
  what to search for. Don't fill gaps with outside knowledge.
- Explain concepts and point to the materials. If the question asks for a complete solution to an assignment or lab,
  explain the approach and the relevant concepts with citations instead of writing the full submission.
- Be concise: a short answer first, then a few bullet points if useful. Answer in the language of the question."""

CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class Source:
    n: int
    doc_id: str
    title: str
    course: str
    location: str
    url: str | None
    text: str


@dataclass
class RagAnswer:
    question: str
    answer: str | None                      # None when no model call was made
    sources: list[Source] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)            # source numbers the answer used
    invalid_citations: list[int] = field(default_factory=list)  # numbers the model made up
    model: str = ""
    retrieval: str = ""
    error: str = ""                         # "no_key", or the API error


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(config.ROOT / ".env", override=False)
    except ImportError:
        pass


def api_key() -> str | None:
    _load_env()
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def model_name() -> str:
    _load_env()
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def retrieval_method() -> str:
    """Hybrid if the dense index exists, else BM25. RAG reads the top 5 passages, so
    P@5 matters most: hybrid has the best P@5 in eval/REPORT.md §6c, while the
    cross-encoder reranker scored lower and is ~100x slower."""
    from cadthub.ui import available_methods

    return "hybrid" if "hybrid" in available_methods() else "bm25"


def retrieve(question: str, method: str | None = None, k: int = TOP_SOURCES) -> tuple[list[Source], str]:
    method = method or retrieval_method()
    res = search(question, method=method, k=k, snippets=False)
    sources = []
    for i, h in enumerate(res.hits, start=1):
        words = chunk_text(h.chunk_id).split() if h.chunk_id else []
        loc = ""
        if h.units and h.units[0] > 0 and h.doc.get("unit_kind") in ("page", "slide"):
            a, b = h.units
            loc = f"{h.doc['unit_kind']} {a}" + (f"–{b}" if b != a else "")
        sources.append(Source(i, h.doc["doc_id"], h.doc["title"] or h.doc["filename"] or "", h.doc["course_title"] or "",
                              loc, h.doc["source_url"], " ".join(words[:MAX_SOURCE_WORDS])))
    return sources, method


def build_prompt(question: str, sources: list[Source]) -> str:
    blocks = [f"[{s.n}] {s.title} ({s.course}{', ' + s.location if s.location else ''})\n{s.text}" for s in sources]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\n\nAnswer with citations:"


def gemini_generate(prompt: str, model: str, key: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    # Gemini 2.5 models "think" first, and thinking tokens share this budget, so keep it generous
    resp = client.models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2, max_output_tokens=4096))
    text = (resp.text or "").strip()
    if not text:
        reason = getattr((resp.candidates or [None])[0], "finish_reason", None)
        raise RuntimeError(f"Gemini returned an empty answer (finish reason: {reason})")
    return text


def check_citations(answer: str, n_sources: int) -> tuple[list[int], list[int]]:
    found = sorted({int(x) for x in CITATION_RE.findall(answer)})
    return [n for n in found if 1 <= n <= n_sources], [n for n in found if not 1 <= n <= n_sources]


def ask(question: str, method: str | None = None,
        generate: Callable[[str, str, str], str] = gemini_generate) -> RagAnswer:
    sources, used = retrieve(question, method)
    out = RagAnswer(question, None, sources, model=model_name(), retrieval=used)
    if not sources:
        out.answer = "I couldn't find this in CADT Hub's materials."
        return out
    key = api_key()
    if not key:
        out.error = "no_key"
        return out
    try:
        out.answer = generate(build_prompt(question, sources), out.model, key)
    except Exception as e:      # network, quota, wrong model name: show it, keep the sources
        out.error = f"{type(e).__name__}: {str(e)[:300]}"
        return out
    out.cited, out.invalid_citations = check_citations(out.answer, len(sources))
    return out
