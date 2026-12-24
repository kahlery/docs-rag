from collections.abc import Callable
from pathlib import Path

import pytest

from docs_rag.chunking import StructureChunker
from docs_rag.embedding import HashEmbedder
from docs_rag.index import sync
from docs_rag.llm import Passage, Reply
from docs_rag.search import Searcher

CORPUS = Path(__file__).parent.parent / "eval" / "corpus"


class ScriptedLLM:
    """Returns prepared replies and records what it was asked."""

    def __init__(self, reply: Reply | Callable[[str, list[Passage]], Reply]):
        self.reply = reply
        self.calls: list[tuple[str, list[Passage]]] = []

    def answer(self, question: str, passages: list[Passage]) -> Reply:
        self.calls.append((question, passages))
        return self.reply(question, passages) if callable(self.reply) else self.reply


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "tea.md").write_text(
        "# Tea\n\n## Green tea\n\nSteep green tea at 80 degrees.\n\n"
        "## Black tea\n\nSteep black tea for four minutes.\n"
    )
    (folder / "coffee.txt").write_text("Grind the coffee beans just before brewing.\n")
    return folder


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "index.db"


@pytest.fixture
def searcher(folder: Path, db_path: Path):
    sync(db_path, folder, StructureChunker(), HashEmbedder())
    searcher = Searcher(db_path)
    yield searcher
    searcher.close()
