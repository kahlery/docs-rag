"""Turn .md, .txt and .pdf bytes into text plus the structure needed for citations."""

import io
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})")
_PAGE_SEPARATOR = "\n\n"


class LoadError(Exception):
    """The file cannot be turned into text."""


@dataclass(frozen=True)
class Heading:
    start: int
    level: int
    title: str


@dataclass(frozen=True)
class Document:
    """Offsets everywhere in this package are code-point indexes into text.

    For .md and .txt files text is the decoded file, unmodified. For PDFs it is the
    extracted text of all pages, joined by a blank line.
    """

    path: str
    text: str
    headings: tuple[Heading, ...] = ()
    page_starts: tuple[int, ...] = ()

    def heading_path(self, offset: int) -> str:
        """Headings in effect at offset, outermost first: "Leave > Parental leave"."""
        stack: list[Heading] = []
        for heading in self.headings:
            if heading.start > offset:
                break
            while stack and stack[-1].level >= heading.level:
                stack.pop()
            stack.append(heading)
        return " > ".join(h.title for h in stack)

    def page(self, offset: int) -> int | None:
        """1-based page number, or None for formats without pages."""
        return bisect_right(self.page_starts, offset) or None


def load_document(path: str, data: bytes) -> Document:
    suffix = PurePath(path).suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path, data)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise LoadError(f"not valid UTF-8: {error}") from error
    return Document(path, text, _parse_headings(text) if suffix == ".md" else ())


def _load_pdf(path: str, data: bytes) -> Document:
    try:
        pages = [page.extract_text() for page in PdfReader(io.BytesIO(data)).pages]
    except (PyPdfError, ValueError, KeyError, TypeError) as error:
        raise LoadError(f"unreadable PDF: {error}") from error
    if not any(page.strip() for page in pages):
        raise LoadError("PDF has no extractable text (scanned?)")
    starts, position = [], 0
    for page in pages:
        starts.append(position)
        position += len(page) + len(_PAGE_SEPARATOR)
    # Broken font maps can yield lone surrogates, which SQLite cannot store.
    text = _PAGE_SEPARATOR.join(pages).encode("utf-8", "replace").decode("utf-8")
    return Document(path, text, page_starts=tuple(starts))


def _parse_headings(text: str) -> tuple[Heading, ...]:
    """ATX headings ("# Title"), ignoring lines inside fenced code blocks."""
    headings: list[Heading] = []
    fence = ""
    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        if match := _FENCE.match(content):
            marker = match[1]
            if not fence:
                fence = marker
            elif marker.startswith(fence) and not content.strip().strip(fence[0]):
                fence = ""
        elif not fence and (match := _HEADING.match(content)):
            headings.append(Heading(offset, len(match[1]), match[2]))
        offset += len(line)
    return tuple(headings)
