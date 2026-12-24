"""The persistent index: one SQLite file with chunks, vectors and an FTS5 table."""

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from docs_rag.chunking import Chunker
from docs_rag.embedding import Embedder
from docs_rag.loading import SUPPORTED_SUFFIXES, LoadError, load_document

# Raise this when the schema, a chunking algorithm or the embedded text changes.
INDEX_VERSION = "1"
_APPLICATION_ID = 0x444F4352  # "DOCR"; marks the file as ours.
_TABLES = ("chunks_fts", "chunks", "documents", "meta")
_SCHEMA = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE documents (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL,"
    " sha256 TEXT NOT NULL)",
    "CREATE TABLE chunks (id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL,"
    " start_char INTEGER NOT NULL, end_char INTEGER NOT NULL, page INTEGER,"
    " vector BLOB NOT NULL)",
    "CREATE INDEX chunks_by_document ON chunks (document_id)",
    "CREATE VIRTUAL TABLE chunks_fts USING fts5(heading, text, tokenize='porter unicode61')",
)


class IndexStateError(Exception):
    """The index is missing, foreign, or was built with another configuration."""


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    chunks: int = 0


def connect(db_path: Path) -> sqlite3.Connection:
    """Open an existing index file."""
    if not db_path.is_file():
        raise IndexStateError(f"no index at {db_path}; run: docs-rag index <folder>")
    connection = sqlite3.connect(db_path, isolation_level=None)
    try:
        _check_ours(connection, db_path)
    except IndexStateError:
        connection.close()
        raise
    return connection


def read_meta(connection: sqlite3.Connection) -> dict[str, str]:
    return dict(connection.execute("SELECT key, value FROM meta"))


def sync(
    db_path: Path, folder: Path, chunker: Chunker, embedder: Embedder, rebuild: bool = False
) -> SyncReport:
    """Make the index match the folder, in one transaction.

    Refuses to touch an index that was built with other settings unless rebuild is set.
    """
    if not folder.is_dir():
        raise IndexStateError(f"not a folder: {folder}")
    root = folder.resolve()
    wanted = {
        "version": INDEX_VERSION,
        "chunker": chunker.spec,
        "embedder": embedder.spec,
        "root": str(root),
    }
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, isolation_level=None)
    with closing(connection), _transaction(connection):
        _prepare(connection, db_path, wanted, rebuild)
        return _sync_files(connection, root, chunker, embedder)


def _prepare(
    connection: sqlite3.Connection, db_path: Path, wanted: dict[str, str], rebuild: bool
) -> None:
    is_new = not connection.execute("SELECT 1 FROM sqlite_master").fetchone()
    if not is_new:
        _check_ours(connection, db_path)
        stored = read_meta(connection)
        if stored == wanted and not rebuild:
            return
        if not rebuild:
            changes = ", ".join(
                f"{key}: {stored.get(key)} -> {value}"
                for key, value in wanted.items()
                if stored.get(key) != value
            )
            raise IndexStateError(
                f"{db_path} was built with other settings ({changes}); "
                "use --rebuild to replace it or --db to keep both"
            )
        for table in _TABLES:
            connection.execute(f"DROP TABLE IF EXISTS {table}")
    connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
    for statement in _SCHEMA:
        connection.execute(statement)
    connection.executemany("INSERT INTO meta VALUES (?, ?)", wanted.items())


def _sync_files(
    connection: sqlite3.Connection, root: Path, chunker: Chunker, embedder: Embedder
) -> SyncReport:
    report = SyncReport()
    known = {
        path: (document_id, digest)
        for document_id, path, digest in connection.execute(
            "SELECT id, path, sha256 FROM documents"
        )
    }
    for path, file in _find_files(root):
        document_id, old_digest = known.pop(path, (None, None))
        try:
            data = file.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest == old_digest:
                report.unchanged.append(path)
                continue
            document = load_document(path, data)
        except (OSError, LoadError) as error:
            report.failed[path] = str(error)
            if document_id is not None:
                _delete_document(connection, document_id)
            continue

        spans = chunker.split(document)
        texts = [document.text[span.start : span.end] for span in spans]
        headings = [document.heading_path(span.start) for span in spans]
        # The heading path gives a chunk from the middle of a section its context.
        inputs = [f"{h}\n\n{t}" if h else t for h, t in zip(headings, texts, strict=True)]
        vectors = embedder.embed_passages(inputs) if inputs else []

        if document_id is not None:
            _delete_document(connection, document_id)
        new_id = connection.execute(
            "INSERT INTO documents (path, sha256) VALUES (?, ?)", (path, digest)
        ).lastrowid
        for span, text, heading, vector in zip(spans, texts, headings, vectors, strict=True):
            chunk_id = connection.execute(
                "INSERT INTO chunks (document_id, start_char, end_char, page, vector)"
                " VALUES (?, ?, ?, ?, ?)",
                (new_id, span.start, span.end, document.page(span.start), vector.tobytes()),
            ).lastrowid
            connection.execute(
                "INSERT INTO chunks_fts (rowid, heading, text) VALUES (?, ?, ?)",
                (chunk_id, heading, text),
            )
        (report.added if document_id is None else report.updated).append(path)

    for path, (document_id, _) in known.items():
        _delete_document(connection, document_id)
        report.removed.append(path)
    report.chunks = connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return report


def _find_files(root: Path) -> Iterator[tuple[str, Path]]:
    """Supported files below root, without hidden ones and links that lead out of root."""
    for file in sorted(root.rglob("*")):
        relative = file.relative_to(root)
        if (
            file.suffix.lower() in SUPPORTED_SUFFIXES
            and not any(part.startswith(".") for part in relative.parts)
            and file.is_file()
            and file.resolve().is_relative_to(root)
        ):
            yield relative.as_posix(), file


def _delete_document(connection: sqlite3.Connection, document_id: int) -> None:
    connection.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE document_id = ?)",
        (document_id,),
    )
    connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
    connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))


def _check_ours(connection: sqlite3.Connection, db_path: Path) -> None:
    try:
        application_id = connection.execute("PRAGMA application_id").fetchone()[0]
    except sqlite3.DatabaseError as error:
        raise IndexStateError(f"{db_path} is not a docs-rag index") from error
    if application_id != _APPLICATION_ID:
        raise IndexStateError(f"{db_path} is not a docs-rag index")


@contextmanager
def _transaction(connection: sqlite3.Connection) -> Iterator[None]:
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")
