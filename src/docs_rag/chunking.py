"""Split a document into spans. A span is only a pair of offsets, never a copy of the text."""

import re
from itertools import pairwise
from typing import NamedTuple, Protocol

from docs_rag.loading import Document

_WHITESPACE = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"[.!?]\s+|\n")
_BLANK_LINE = re.compile(r"\n[ \t\r]*\n\s*")


class Span(NamedTuple):
    start: int
    end: int


class Chunker(Protocol):
    spec: str
    """Identifies the algorithm and its settings; stored in the index."""

    def split(self, document: Document) -> list[Span]: ...


class FixedChunker:
    """Windows of at most size characters that overlap and ignore document structure."""

    def __init__(self, size: int = 800, overlap: int = 150):
        if not 0 <= overlap < size // 2:
            raise ValueError("overlap must be at least 0 and less than half of size")
        self.size, self.overlap = size, overlap
        self.spec = f"fixed:{size}:{overlap}"

    def split(self, document: Document) -> list[Span]:
        whole = Span(0, len(document.text))
        return _windows(document.text, whole, self.size, self.overlap, _WHITESPACE)


class StructureChunker:
    """Packs whole paragraphs up to size characters and never crosses a heading or page.

    A paragraph longer than size is cut at sentence ends.
    """

    def __init__(self, size: int = 800):
        if size < 2:
            raise ValueError("size must be at least 2")
        self.size = size
        self.spec = f"structure:{size}"

    def split(self, document: Document) -> list[Span]:
        text = document.text
        headings = {heading.start: heading for heading in document.headings}
        bounds = sorted({0, len(text), *headings, *document.page_starts})
        spans: list[Span] = []
        for start, end in pairwise(bounds):
            heading, following = headings.get(start), headings.get(end)
            bare = heading and "\n" not in text[start:end].strip()
            if bare and following and following.level > heading.level:
                continue  # Only a title; it stays in the heading path of its subsections.
            spans += self._pack(text, Span(start, end), has_heading=heading is not None)
        return spans

    def _pack(self, text: str, section: Span, has_heading: bool) -> list[Span]:
        spans: list[Span] = []
        start = end = section.start
        breaks = [m.end() for m in _BLANK_LINE.finditer(text, section.start, section.end)]
        paragraphs = [Span(*pair) for pair in pairwise([section.start, *breaks, section.end])]
        for paragraph in paragraphs:
            # Do not leave the heading line alone in a chunk.
            only_heading = has_heading and not spans and end == paragraphs[0].end
            if paragraph.end - start > self.size and end > start and not only_heading:
                spans += _trimmed(text, start, end)
                start = paragraph.start
            end = paragraph.end
            if end - start > self.size:
                spans += _windows(text, Span(start, end), self.size, 0, _SENTENCE_END)
                start = end
        return spans + _trimmed(text, start, end)


def make_chunker(spec: str) -> Chunker:
    name, *args = spec.split(":")
    kinds = {"fixed": FixedChunker, "structure": StructureChunker}
    try:
        return kinds[name](*map(int, args))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"invalid chunker {spec!r}, expected fixed[:SIZE[:OVERLAP]] or structure[:SIZE]"
        ) from error


def _windows(
    text: str, span: Span, size: int, overlap: int, preferred_break: re.Pattern[str]
) -> list[Span]:
    spans: list[Span] = []
    start = span.start
    while start < span.end:
        stop = min(start + size, span.end)
        if stop < span.end:
            # Break in the second half of the window, so every step makes progress.
            middle = start + size // 2
            for pattern in (preferred_break, _WHITESPACE):
                if matches := list(pattern.finditer(text, middle, stop)):
                    stop = matches[-1].end()
                    break
        spans += _trimmed(text, start, stop)
        if stop == span.end:
            break
        start = stop - overlap
        if overlap and (gap := _WHITESPACE.search(text, start, stop)):
            start = gap.end()
    return spans


def _trimmed(text: str, start: int, end: int) -> list[Span]:
    """The span without surrounding whitespace, or nothing if that is all there is."""
    piece = text[start:end]
    if not piece.strip():
        return []
    return [Span(start + len(piece) - len(piece.lstrip()), start + len(piece.rstrip()))]
