import pytest

from docs_rag.chunking import StructureChunker
from docs_rag.embedding import HashEmbedder
from docs_rag.index import IndexStateError, sync
from docs_rag.search import MODES, Searcher, fuse


@pytest.mark.parametrize("mode", MODES)
def test_each_mode_finds_the_right_chunk_with_its_location(searcher, folder, mode):
    hit = searcher.search("steep green tea degrees", 3, mode)[0]
    assert (hit.path, hit.heading) == ("tea.md", "Tea > Green tea")
    assert (folder / "tea.md").read_text()[hit.start : hit.end] == hit.text


def test_bm25_matches_word_forms(searcher):
    assert searcher.search("grinding", 1, "bm25")[0].path == "coffee.txt"


@pytest.mark.parametrize("query", ['tea" OR *', "NEAR(tea", "heading:tea", "-tea ^", "tea AND"])
def test_fts_syntax_in_queries_is_harmless(searcher, query):
    assert searcher.search(query, 3, "bm25")


@pytest.mark.parametrize("query", ["", "  ", "?!"])
def test_queries_without_words_do_not_fail(searcher, query):
    assert searcher.search(query, 3, "bm25") == []
    searcher.search(query, 3, "hybrid")


def test_k_limits_the_number_of_hits(searcher):
    assert [len(searcher.search("tea coffee", k, "hybrid")) for k in (1, 2)] == [1, 2]


def test_fusion_prefers_items_ranked_well_by_both():
    first = [(1, 0.9), (2, 0.8), (3, 0.7)]
    second = [(4, 12.0), (2, 11.0), (3, 1.0)]
    assert [chunk_id for chunk_id, _ in fuse([first, second])] == [2, 3, 1, 4]


def test_empty_folder_gives_an_empty_index(tmp_path, db_path):
    (tmp_path / "empty").mkdir()
    sync(db_path, tmp_path / "empty", StructureChunker(), HashEmbedder())
    searcher = Searcher(db_path)
    assert all(searcher.search("tea", 5, mode) == [] for mode in MODES)
    searcher.close()


def test_missing_index_is_an_error(tmp_path):
    with pytest.raises(IndexStateError, match="no index"):
        Searcher(tmp_path / "none.db")
