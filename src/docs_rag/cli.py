"""Command line interface."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import anthropic

from docs_rag.answer import ask, location
from docs_rag.chunking import make_chunker
from docs_rag.embedding import DEFAULT_EMBEDDER, make_embedder
from docs_rag.evaluate import evaluate_answers, evaluate_retrieval, load_questions, render_table
from docs_rag.index import IndexStateError, sync
from docs_rag.llm import DEFAULT_MODEL, ClaudeLLM
from docs_rag.search import DEFAULT_MODE, MODES, Searcher

DEFAULT_DB = Path(".docs-rag/index.db")
DEFAULT_CHUNKER = "structure:800"


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except (IndexStateError, ValueError, OSError, sqlite3.Error) as error:
        message = str(error)
    except anthropic.AnthropicError as error:
        message = f"Claude API: {error}"
    except TypeError as error:
        # The SDK reports missing credentials this way, when the request is sent.
        if "authentication method" not in str(error):
            raise
        message = "no Claude credentials; run: ant auth login   # or set ANTHROPIC_API_KEY"
    print(f"error: {_printable(message)}", file=sys.stderr)
    return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docs-rag", description="RAG over your own documents")
    commands = parser.add_subparsers(required=True, metavar="command")

    index = commands.add_parser("index", help="create or update the index of a folder")
    index.add_argument("folder", type=Path)
    index.add_argument("--chunker", default=DEFAULT_CHUNKER)
    index.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    index.add_argument(
        "--rebuild", action="store_true", help="replace an index with other settings"
    )
    index.set_defaults(run=_index)

    search = commands.add_parser("search", help="show the best matching chunks")
    search.add_argument("query")
    search.set_defaults(run=_search)

    question = commands.add_parser("ask", help="answer a question with citations (billed API call)")
    question.add_argument("question")
    question.add_argument("--model", default=DEFAULT_MODEL)
    question.set_defaults(run=_ask)

    for command in (index, search, question):
        command.add_argument("--db", type=Path, default=DEFAULT_DB)
    for command in (search, question):
        command.add_argument("-k", type=_positive, default=5, help="number of chunks")
        command.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)

    evaluate = commands.add_parser("eval", help="measure retrieval on labelled questions")
    evaluate.add_argument("--corpus", type=Path, default=Path("eval/corpus"))
    evaluate.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    evaluate.add_argument("--chunkers", nargs="+", default=["fixed:800:150", DEFAULT_CHUNKER])
    evaluate.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    evaluate.add_argument("--out", type=Path, help="write all results to this JSON file")
    evaluate.add_argument(
        "--answers", action="store_true", help="also evaluate answers (billed: one call a question)"
    )
    evaluate.add_argument("--model", default=DEFAULT_MODEL, help="model for --answers")
    evaluate.set_defaults(run=_eval)
    return parser


def _index(args: argparse.Namespace) -> int:
    chunker, embedder = make_chunker(args.chunker), make_embedder(args.embedder)
    report = sync(args.db, args.folder, chunker, embedder, args.rebuild)
    print(
        f"{len(report.added)} added, {len(report.updated)} updated, "
        f"{len(report.unchanged)} unchanged, {len(report.removed)} removed, "
        f"{len(report.failed)} failed; {report.chunks} chunks in {args.db}"
    )
    for path, reason in report.failed.items():
        print(_printable(f"failed: {path}: {reason}"), file=sys.stderr)
    return 1 if report.failed else 0


def _search(args: argparse.Namespace) -> int:
    with closing(Searcher(args.db)) as searcher:
        hits = searcher.search(args.query, args.k, args.mode)
    for rank, hit in enumerate(hits, start=1):
        print(_printable(f"{rank}. {location(hit.path, hit.heading, hit.page)}  {hit.score:.4f}"))
        print(f"   {_shorten(hit.text)}")
    return 0


def _ask(args: argparse.Namespace) -> int:
    with closing(Searcher(args.db)) as searcher:
        answer = ask(args.question, searcher, ClaudeLLM(args.model), args.k, args.mode)
    if answer.status != "answered":
        messages = {
            "not_found": "The documents do not contain the answer.",
            "ungrounded": "No answer: the model's reply had no citation that could be verified.",
            "declined": "The model declined to answer.",
            "incomplete": "No answer: the model's reply was cut off.",
        }
        print(_printable(f"{messages[answer.status]} {answer.detail}".strip()))
        return 0 if answer.status == "not_found" else 1
    print(_printable(answer.text) + "\n")
    for number, c in enumerate(answer.citations, start=1):
        print(_printable(f"[{number}] {location(c.path, c.heading, c.page)}"))
        print(f'    "{_shorten(c.quote)}"')
    if answer.rejected_citations:
        print(f"({answer.rejected_citations} citations failed verification and were dropped)")
    return 0


def _eval(args: argparse.Namespace) -> int:
    questions = load_questions(args.questions, args.corpus)
    embedder = make_embedder(args.embedder)
    chunkers = [make_chunker(spec) for spec in args.chunkers]
    results = evaluate_retrieval(args.corpus, questions, chunkers, embedder)
    results["answers"] = None
    print(render_table(results))
    if args.answers:
        llm = ClaudeLLM(args.model)
        chunker = make_chunker(DEFAULT_CHUNKER)
        scores = evaluate_answers(args.corpus, questions, chunker, embedder, llm)
        results["answers"] = {"model": args.model, **scores}
        print(json.dumps(results["answers"], indent=2))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    return 0


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _shorten(text: str, limit: int = 200) -> str:
    text = _printable(" ".join(text.split()))
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _printable(text: str) -> str:
    """Drop control characters: document text must not send escape codes to the terminal."""
    return "".join(c for c in text if c.isprintable() or c == "\n")
