"""Measure retrieval, and answers when an LLM is given, against labelled questions.

Labels are quoted passages of the source files, not chunk ids, so chunkers can be compared.
"""

import itertools
import json
import math
import platform
import re
import statistics
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from docs_rag.answer import Answer, ask
from docs_rag.chunking import Chunker
from docs_rag.embedding import Embedder
from docs_rag.index import sync
from docs_rag.llm import LLM
from docs_rag.loading import load_document
from docs_rag.search import DEFAULT_MODE, MODES, Hit, Mode, Searcher

CUTOFFS = (1, 3, 5, 10)
DEPTH = max(CUTOFFS)
BUDGET = 2000  # Characters of context, to compare chunkers whose chunks differ in size.
UNANSWERABLE = "unanswerable"


@dataclass(frozen=True)
class Target:
    """A passage that answers a question."""

    path: str
    start: int
    end: int


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    text: str
    targets: tuple[Target, ...]


def load_questions(questions_file: Path, corpus: Path) -> list[Question]:
    questions = []
    for line in questions_file.read_text("utf-8").splitlines():
        row = json.loads(line)
        targets = tuple(_locate(corpus, r["path"], r["quote"]) for r in row["relevant"])
        if bool(targets) == (row["kind"] == UNANSWERABLE):
            raise ValueError(f"{row['id']}: exactly the unanswerable questions have no passage")
        questions.append(Question(row["id"], row["kind"], row["question"], targets))
    return questions


def _locate(corpus: Path, path: str, quote: str) -> Target:
    """Find a quote, ignoring line wrapping. It has to occur exactly once."""
    text = load_document(path, (corpus / path).read_bytes()).text
    matches = list(re.finditer(r"\s+".join(map(re.escape, quote.split())), text))
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one match, found {len(matches)}: {quote!r}")
    return Target(path, *matches[0].span())


def target_ranks(targets: tuple[Target, ...], hits: list[Hit]) -> list[int | None]:
    """For each target, the 1-based rank of the first hit that contains all of it."""
    return [
        next(
            (
                rank
                for rank, hit in enumerate(hits, start=1)
                if hit.path == t.path and hit.start <= t.start and t.end <= hit.end
            ),
            None,
        )
        for t in targets
    ]


def recall_at(k: int, ranks: list[int | None]) -> float:
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)


def hits_within(budget: int, hits: list[Hit]) -> int:
    """How many of the leading hits fit into a budget of characters."""
    sizes = itertools.accumulate(len(hit.text) for hit in hits)
    return sum(size <= budget for size in sizes)


def reciprocal_rank(ranks: list[int | None]) -> float:
    return max((1 / rank for rank in ranks if rank), default=0.0)


def ndcg_at(k: int, ranks: list[int | None]) -> float:
    """nDCG over targets. Targets found in the same hit take successive positions, so finding
    two at once is never worse than finding them in separate hits, and the maximum stays 1."""
    gain, position = 0.0, 0
    for rank in sorted(rank for rank in ranks if rank):
        position = max(rank, position + 1)
        if position <= k:
            gain += 1 / math.log2(position + 1)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(ranks)) + 1))
    return gain / ideal


def separation(positives: list[float], negatives: list[float]) -> float:
    """ROC AUC: how often a positive scores above a negative. 0.5 is chance, 1 is perfect."""
    wins = sum((p > n) + (p == n) / 2 for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def evaluate_retrieval(
    corpus: Path, questions: list[Question], chunkers: list[Chunker], embedder: Embedder
) -> dict:
    runs, intact, score_separation = [], {}, {}
    for chunker in chunkers:
        with tempfile.TemporaryDirectory() as folder:
            db_path = Path(folder) / "index.db"
            report = sync(db_path, corpus, chunker, embedder)
            if report.failed:
                raise ValueError(f"could not load: {report.failed}")
            with closing(Searcher(db_path, embedder)) as searcher:
                for mode in MODES:
                    run = _run(searcher, questions, mode)
                    runs.append({"chunker": chunker.spec, "chunks": report.chunks, **run})
                all_hits = {
                    q.id: searcher.search(q.text, report.chunks, "vector") for q in questions
                }
        found = [rank for q in questions for rank in target_ranks(q.targets, all_hits[q.id])]
        intact[chunker.spec] = f"{sum(rank is not None for rank in found)}/{len(found)}"
        top_scores = [
            [all_hits[q.id][0].score for q in questions if bool(q.targets) == answerable]
            for answerable in (True, False)
        ]
        score_separation[chunker.spec] = round(separation(*top_scores), 3)
    return {
        "embedder": embedder.spec,
        "documents": len(report.added),
        "questions": dict(Counter(q.kind for q in questions)),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "runs": runs,
        "labelled_passages_inside_one_chunk": intact,
        "top_score_auc_answerable_vs_unanswerable": score_separation,
    }


def _run(searcher: Searcher, questions: list[Question], mode: Mode) -> dict:
    searcher.search("warm up", DEPTH, mode)
    ranks: dict[str, list[int | None]] = {}
    latencies, context_sizes, budget_recalls = [], [], []
    for question in questions:
        started = time.perf_counter()
        hits = searcher.search(question.text, DEPTH, mode)
        latencies.append((time.perf_counter() - started) * 1000)
        if question.targets:
            ranks[question.id] = target_ranks(question.targets, hits)
            context_sizes.append(sum(len(hit.text) for hit in hits[:5]))
            budget_recalls.append(recall_at(hits_within(BUDGET, hits), ranks[question.id]))

    def mean(metric: Callable[[list[int | None]], float], kind: str | None = None) -> float:
        chosen = [ranks[q.id] for q in questions if q.targets and kind in (None, q.kind)]
        return round(statistics.fmean(map(metric, chosen)), 3)

    kinds = sorted({q.kind for q in questions if q.targets})
    return {
        "mode": mode,
        **{f"recall@{k}": mean(lambda r, k=k: recall_at(k, r)) for k in CUTOFFS},
        f"mrr@{DEPTH}": mean(reciprocal_rank),
        f"ndcg@{DEPTH}": mean(lambda r: ndcg_at(DEPTH, r)),
        "recall@5_by_kind": {kind: mean(lambda r: recall_at(5, r), kind) for kind in kinds},
        f"recall@{BUDGET}chars": round(statistics.fmean(budget_recalls), 3),
        "context_chars@5": round(statistics.fmean(context_sizes)),
        "latency_ms_p50": round(statistics.median(latencies), 2),
        "latency_ms_p95": round(statistics.quantiles(latencies, n=20)[-1], 2),
        "incomplete@5": [id_ for id_, r in ranks.items() if recall_at(5, r) < 1],
    }


def evaluate_answers(
    corpus: Path, questions: list[Question], chunker: Chunker, embedder: Embedder, llm: LLM
) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        db_path = Path(folder) / "index.db"
        sync(db_path, corpus, chunker, embedder)
        with closing(Searcher(db_path, embedder)) as searcher:
            answers = {q.id: ask(q.text, searcher, llm) for q in questions}
    return {"chunker": chunker.spec, "mode": DEFAULT_MODE, **score_answers(questions, answers)}


def score_answers(questions: list[Question], answers: dict[str, Answer]) -> dict:
    """A refusal is not_found or ungrounded. Declined and incomplete replies count as neither
    an answer nor a refusal, so they lower both accuracies."""

    def is_refusal(answer: Answer) -> bool:
        return answer.status in ("not_found", "ungrounded")

    answerable = [q for q in questions if q.targets]
    unanswerable = [q for q in questions if not q.targets]
    answered = [q for q in answerable if answers[q.id].status == "answered"]
    refused = [q for q in unanswerable if is_refusal(answers[q.id])]
    valid = sum(len(a.citations) for a in answers.values())
    rejected = sum(a.rejected_citations for a in answers.values())
    on_target = [q for q in answered if _cites_target(answers[q.id], q.targets)]
    return {
        "citation_validity": _ratio(valid, valid + rejected),
        "refusal_accuracy": _ratio(len(answered) + len(refused), len(questions)),
        "answerable_answered": _ratio(len(answered), len(answerable)),
        "unanswerable_refused": _ratio(len(refused), len(unanswerable)),
        "answers_citing_a_labelled_passage": _ratio(len(on_target), len(answered)),
        "statuses": dict(Counter(a.status for a in answers.values())),
    }


def _cites_target(answer: Answer, targets: tuple[Target, ...]) -> bool:
    return any(
        c.path == t.path and c.start < t.end and t.start < c.end
        for c in answer.citations
        for t in targets
    )


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def render_table(results: dict) -> str:
    """The Markdown table shown by the CLI and in the README."""
    metrics = [f"recall@{k}" for k in CUTOFFS] + [
        f"recall@{BUDGET}chars",
        f"mrr@{DEPTH}",
        f"ndcg@{DEPTH}",
    ]
    header = ["chunker", "mode", "chunks", *metrics, "context chars@5", "p50 ms", "p95 ms"]
    rows = [
        [
            run["chunker"],
            run["mode"],
            str(run["chunks"]),
            *(f"{run[metric]:.3f}" for metric in metrics),
            str(run["context_chars@5"]),
            f"{run['latency_ms_p50']:.1f}",
            f"{run['latency_ms_p95']:.1f}",
        ]
        for run in results["runs"]
    ]
    align = ["---", "---", *["---:"] * (len(header) - 2)]
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, align, *rows])
