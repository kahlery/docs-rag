import random
from itertools import pairwise

import pytest
from conftest import CORPUS

from docs_rag.chunking import FixedChunker, StructureChunker, make_chunker
from docs_rag.loading import Document, load_document

CHUNKERS = [FixedChunker(200, 50), FixedChunker(40, 0), StructureChunker(200), StructureChunker(40)]


def corpus_documents() -> list[Document]:
    files = [f for f in sorted(CORPUS.rglob("*")) if f.is_file()]
    return [load_document(f.relative_to(CORPUS).as_posix(), f.read_bytes()) for f in files]


def random_documents() -> list[Document]:
    rng = random.Random(7)
    pieces = ["word ", "é🫖", "\n", "\n\n", "\r\n\r\n", "\n# Title\n", "\n## Sub\n", ". ", "x" * 90]
    texts = ["".join(rng.choices(pieces, k=rng.randrange(60))) for _ in range(200)]
    return [load_document("random.md", text.encode()) for text in texts]


@pytest.mark.parametrize("chunker", CHUNKERS, ids=lambda c: c.spec)
@pytest.mark.parametrize("documents", [corpus_documents, random_documents])
def test_spans_are_bounded_and_lose_only_whitespace_and_titles(chunker, documents):
    for document in documents():
        text = document.text
        spans = chunker.split(document)
        assert spans == sorted(spans)
        uncovered = set(range(len(text)))
        for start, end in spans:
            assert text[start:end] == text[start:end].strip() != ""
            assert end - start <= chunker.size
            uncovered -= set(range(start, end))
        for heading in document.headings:
            uncovered -= set(range(heading.start, text.index("\n", heading.start)))
        assert not "".join(text[i] for i in uncovered).strip()


def test_fixed_chunks_overlap_and_do_not_cut_words():
    text = " ".join(f"word{i}" for i in range(200))
    spans = FixedChunker(100, 30).split(Document("a.txt", text))
    assert all(before.start < after.start < before.end for before, after in pairwise(spans))
    assert all(set(text[start:end].split()) <= set(text.split()) for start, end in spans)


def test_structure_chunks_never_cross_a_heading_or_page():
    for document in corpus_documents():
        bounds = [h.start for h in document.headings] + list(document.page_starts)
        for start, end in StructureChunker(800).split(document):
            assert not [bound for bound in bounds if start < bound < end]


def test_structure_keeps_heading_with_its_text():
    text = "# Title\n\n## Section\n\n" + "A sentence of text. " * 10
    spans = StructureChunker(100).split(load_document("a.md", text.encode()))
    chunks = [text[start:end] for start, end in spans]
    assert chunks[0].startswith("## Section\n\nA sentence")
    assert all(chunk.endswith(".") for chunk in chunks)


def test_specs_round_trip():
    for chunker in CHUNKERS:
        assert make_chunker(chunker.spec).spec == chunker.spec


@pytest.mark.parametrize(
    "spec", ["", "magic", "fixed:x", "fixed:100:50", "structure:1:2", "fixed:0"]
)
def test_invalid_specs_are_rejected(spec):
    with pytest.raises(ValueError, match="invalid chunker"):
        make_chunker(spec)
