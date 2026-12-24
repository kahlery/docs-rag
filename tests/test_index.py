import sqlite3

import numpy as np
import pytest

from docs_rag.chunking import FixedChunker, StructureChunker
from docs_rag.embedding import HashEmbedder, make_embedder
from docs_rag.index import IndexStateError, sync
from docs_rag.search import Searcher

CHUNKER = StructureChunker()


class CountingEmbedder(HashEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded: list[str] = []

    def embed_passages(self, texts):
        self.embedded += texts
        return super().embed_passages(texts)


def indexed_texts(db_path) -> list[str]:
    searcher = Searcher(db_path)
    hits = searcher.search("steep coffee tea milk", 50, "vector")
    searcher.close()
    return [hit.text for hit in hits]


def test_only_changed_files_are_embedded_again(folder, db_path):
    sync(db_path, folder, CHUNKER, HashEmbedder())
    (folder / "coffee.txt").write_text("Coffee with milk.")
    (folder / "sub").mkdir()
    (folder / "sub" / "milk.md").write_text("Heat the milk.")
    embedder = CountingEmbedder()

    report = sync(db_path, folder, CHUNKER, embedder)

    assert report.added == ["sub/milk.md"]
    assert report.updated == ["coffee.txt"]
    assert report.unchanged == ["tea.md"]
    assert report.removed == []
    assert sorted(embedder.embedded) == ["Coffee with milk.", "Heat the milk."]
    assert not any("Grind" in text for text in indexed_texts(db_path))


def test_deleted_files_disappear_from_every_search_mode(folder, db_path):
    sync(db_path, folder, CHUNKER, HashEmbedder())
    (folder / "coffee.txt").unlink()
    assert sync(db_path, folder, CHUNKER, HashEmbedder()).removed == ["coffee.txt"]
    searcher = Searcher(db_path)
    assert searcher.search("coffee beans", 5, "bm25") == []
    assert all(hit.path == "tea.md" for hit in searcher.search("coffee beans", 5, "hybrid"))
    searcher.close()


def test_file_that_became_unreadable_is_reported_and_removed(folder, db_path):
    sync(db_path, folder, CHUNKER, HashEmbedder())
    (folder / "coffee.txt").write_bytes(b"\xff\xff")
    assert list(sync(db_path, folder, CHUNKER, HashEmbedder()).failed) == ["coffee.txt"]
    assert not any("coffee" in text for text in indexed_texts(db_path))


@pytest.mark.parametrize(
    ("chunker", "embedder"), [(FixedChunker(), HashEmbedder()), (CHUNKER, HashEmbedder(64))]
)
def test_other_settings_need_an_explicit_rebuild(folder, db_path, chunker, embedder):
    sync(db_path, folder, CHUNKER, HashEmbedder())
    before = db_path.read_bytes()
    with pytest.raises(IndexStateError, match="--rebuild"):
        sync(db_path, folder, chunker, embedder)
    assert db_path.read_bytes() == before

    report = sync(db_path, folder, chunker, embedder, rebuild=True)
    assert len(report.added) == 2
    assert not report.unchanged


def test_another_folder_does_not_replace_the_index(folder, db_path, tmp_path):
    sync(db_path, folder, CHUNKER, HashEmbedder())
    (tmp_path / "other").mkdir()
    with pytest.raises(IndexStateError, match="root"):
        sync(db_path, tmp_path / "other", CHUNKER, HashEmbedder())


def test_searching_with_another_embedder_is_refused(folder, db_path):
    sync(db_path, folder, CHUNKER, HashEmbedder())
    with pytest.raises(IndexStateError, match="hash:64"):
        Searcher(db_path, HashEmbedder(64))


def test_failure_while_indexing_leaves_the_old_index(folder, db_path):
    class Broken(HashEmbedder):
        def embed_passages(self, texts):
            raise RuntimeError("boom")

    sync(db_path, folder, CHUNKER, HashEmbedder())
    before = indexed_texts(db_path)
    (folder / "coffee.txt").unlink()
    (folder / "tea.md").write_text("changed")
    with pytest.raises(RuntimeError):
        sync(db_path, folder, CHUNKER, Broken())
    assert indexed_texts(db_path) == before


def test_foreign_database_is_never_modified(folder, tmp_path):
    foreign = tmp_path / "foreign.db"
    connection = sqlite3.connect(foreign)
    connection.execute("CREATE TABLE documents (precious TEXT)")
    connection.commit()
    connection.close()
    before = foreign.read_bytes()
    with pytest.raises(IndexStateError, match="not a docs-rag index"):
        sync(foreign, folder, CHUNKER, HashEmbedder(), rebuild=True)
    assert foreign.read_bytes() == before


def test_hidden_files_and_links_out_of_the_folder_are_skipped(folder, db_path, tmp_path):
    (tmp_path / "private.txt").write_text("private")
    (folder / "link.txt").symlink_to(tmp_path / "private.txt")
    (folder / ".hidden").mkdir()
    (folder / ".hidden" / "a.txt").write_text("hidden")
    assert sync(db_path, folder, CHUNKER, HashEmbedder()).added == ["coffee.txt", "tea.md"]


def test_hash_embedder_is_deterministic_and_normalised():
    first, second = (HashEmbedder().embed_passages(["green tea", "", "coffee"]) for _ in range(2))
    assert np.array_equal(first, second)
    assert np.allclose(np.linalg.norm(first, axis=1), [1, 0, 1])


@pytest.mark.parametrize("spec", ["", "other:x", "fastembed", "hash:x", "hash:0"])
def test_invalid_embedder_specs_are_rejected(spec):
    with pytest.raises(ValueError):
        make_embedder(spec)
