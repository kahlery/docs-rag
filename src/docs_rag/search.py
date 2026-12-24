"""Vector, BM25 and hybrid search over an index."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from docs_rag.embedding import Embedder, make_embedder
from docs_rag.index import INDEX_VERSION, IndexStateError, connect, read_meta

Mode = Literal["vector", "bm25", "hybrid"]
MODES: tuple[Mode, ...] = get_args(Mode)

DEFAULT_MODE: Mode = "vector"  # Best on the sample questions; see the results in the README.
RRF_K = 60  # The constant from the original reciprocal rank fusion paper.
CANDIDATES = 50  # How deep each ranking goes before fusion.


@dataclass(frozen=True)
class Hit:
    path: str
    start: int
    end: int
    text: str
    heading: str
    page: int | None
    score: float
    """Cosine similarity, BM25 or RRF score: comparable within one mode only."""


class Searcher:
    """Reads the whole vector matrix into memory; open a new one after re-indexing."""

    def __init__(self, db_path: Path, embedder: Embedder | None = None):
        self._connection = connect(db_path)
        meta = read_meta(self._connection)
        if meta["version"] != INDEX_VERSION:
            raise IndexStateError(f"{db_path} has an old format; run index again with --rebuild")
        if embedder and embedder.spec != meta["embedder"]:
            raise IndexStateError(
                f"{db_path} was built with {meta['embedder']}, not with {embedder.spec}"
            )
        self.root = Path(meta["root"])
        self._embedder = embedder
        self._embedder_spec = meta["embedder"]
        rows = self._connection.execute("SELECT id, vector FROM chunks ORDER BY id").fetchall()
        self._ids = [row[0] for row in rows]
        self._vectors = np.array([np.frombuffer(row[1], dtype=np.float32) for row in rows])

    def search(self, query: str, k: int = 5, mode: Mode = DEFAULT_MODE) -> list[Hit]:
        if mode == "vector":
            ranking = self._vector(query, k)
        elif mode == "bm25":
            ranking = self._bm25(query, k)
        else:
            depth = max(k, CANDIDATES)
            ranking = fuse([self._vector(query, depth), self._bm25(query, depth)])[:k]
        return [self._hit(chunk_id, score) for chunk_id, score in ranking]

    def close(self) -> None:
        self._connection.close()

    def _vector(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self._ids or not query.strip():
            return []
        if self._embedder is None:  # BM25 alone never has to load a model.
            self._embedder = make_embedder(self._embedder_spec)
        scores = self._vectors @ self._embedder.embed_query(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self._ids[i], float(scores[i])) for i in order]

    def _bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        # Quoting each word keeps user input from being read as FTS5 query syntax.
        words = " OR ".join(f'"{word}"' for word in re.findall(r"\w+", query))
        if not words:
            return []
        rows = self._connection.execute(
            "SELECT rowid, -bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ?"
            " ORDER BY score DESC, rowid LIMIT ?",
            (words, k),
        )
        return rows.fetchall()

    def _hit(self, chunk_id: int, score: float) -> Hit:
        row = self._connection.execute(
            "SELECT path, start_char, end_char, text, heading, page FROM chunks"
            " JOIN documents ON documents.id = document_id"
            " JOIN chunks_fts ON chunks_fts.rowid = chunks.id WHERE chunks.id = ?",
            (chunk_id,),
        ).fetchone()
        return Hit(*row, score)


def fuse(rankings: list[list[tuple[int, float]]]) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: uses ranks only, so the score scales do not matter."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
