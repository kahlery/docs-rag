"""Ask the LLM, then check every citation against the file on disk."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from docs_rag.llm import LLM, NOT_FOUND, Passage, RawCitation
from docs_rag.loading import Document, LoadError, load_document
from docs_rag.search import DEFAULT_MODE, Hit, Mode, Searcher

Status = Literal["answered", "not_found", "ungrounded", "declined", "incomplete"]


@dataclass(frozen=True)
class Citation:
    path: str
    start: int
    end: int
    quote: str
    heading: str
    page: int | None


@dataclass(frozen=True)
class Answer:
    """Only status "answered" carries text.

    not_found: nothing was retrieved, or the model says the documents lack the answer.
    ungrounded: the model answered, but no citation survived verification.
    declined / incomplete: the model refused, or its output was cut off.
    """

    status: Status
    text: str = ""
    citations: tuple[Citation, ...] = ()
    rejected_citations: int = 0
    detail: str = ""


def ask(
    question: str, searcher: Searcher, llm: LLM, k: int = 5, mode: Mode = DEFAULT_MODE
) -> Answer:
    hits = searcher.search(question, k, mode)
    if not hits:
        return Answer("not_found")
    passages = [Passage(location(hit.path, hit.heading, hit.page), hit.text) for hit in hits]
    reply = llm.answer(question, passages)
    if reply.outcome != "complete":
        return Answer(reply.outcome, detail=reply.detail)
    if NOT_FOUND in "".join(segment.text for segment in reply.segments):
        return Answer("not_found")

    documents: dict[str, Document | None] = {}
    citations: list[Citation] = []
    rejected = 0
    text = ""
    for segment in reply.segments:
        text += segment.text
        for raw in segment.citations:
            citation = _verify(raw, hits, searcher.root, documents)
            if citation is None:
                rejected += 1
                continue
            if citation not in citations:
                citations.append(citation)
            text += f"[{citations.index(citation) + 1}]"
    if not citations:
        return Answer("ungrounded", rejected_citations=rejected)
    return Answer("answered", text.strip(), tuple(citations), rejected)


def location(path: str, heading: str, page: int | None) -> str:
    return path + (f" > {heading}" if heading else "") + (f" (page {page})" if page else "")


def _verify(
    raw: RawCitation, hits: list[Hit], root: Path, documents: dict[str, Document | None]
) -> Citation | None:
    """The citation in source coordinates, or None unless the file has that exact quote there."""
    if not 0 <= raw.passage < len(hits):
        return None
    hit = hits[raw.passage]
    if not (0 <= raw.start < raw.end <= len(hit.text) and raw.quote.strip()):
        return None
    if hit.path not in documents:
        try:
            documents[hit.path] = load_document(hit.path, (root / hit.path).read_bytes())
        except (OSError, LoadError):
            documents[hit.path] = None
    document = documents[hit.path]
    start, end = hit.start + raw.start, hit.start + raw.end
    if document is None or document.text[start:end] != raw.quote:
        return None
    return Citation(
        hit.path, start, end, raw.quote, document.heading_path(start), document.page(start)
    )
