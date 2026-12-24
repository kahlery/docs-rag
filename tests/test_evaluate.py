import json
import math
from pathlib import Path

import pytest
from conftest import CORPUS, ScriptedLLM

from docs_rag.answer import Answer, Citation
from docs_rag.chunking import FixedChunker, StructureChunker
from docs_rag.embedding import HashEmbedder
from docs_rag.evaluate import (
    Question,
    Target,
    evaluate_answers,
    evaluate_retrieval,
    hits_within,
    load_questions,
    ndcg_at,
    recall_at,
    reciprocal_rank,
    render_table,
    score_answers,
    separation,
    target_ranks,
)
from docs_rag.llm import NOT_FOUND, Reply, Segment
from docs_rag.search import Hit

PROJECT = Path(__file__).parent.parent
QUESTIONS = PROJECT / "eval" / "questions.jsonl"


def hit(path: str, start: int, end: int) -> Hit:
    return Hit(path, start, end, "x" * (end - start), "", None, 0.0)


def test_a_target_counts_only_when_one_hit_contains_all_of_it():
    hits = [hit("a", 0, 15), hit("b", 0, 99), hit("a", 5, 25), hit("a", 0, 30)]
    targets = (Target("a", 10, 20), Target("a", 0, 5), Target("a", 28, 40))
    assert target_ranks(targets, hits) == [3, 1, None]


def test_recall_and_reciprocal_rank():
    assert recall_at(3, [3, 4, None, 1]) == 0.5
    assert reciprocal_rank([None, 4, 2]) == 0.5
    assert reciprocal_rank([None]) == 0


def test_ndcg():
    assert ndcg_at(10, [1]) == 1
    assert ndcg_at(10, [3]) == pytest.approx(1 / math.log2(4))
    assert ndcg_at(10, [2, 1]) == ndcg_at(10, [1, 1]) == 1
    assert ndcg_at(2, [3, None]) == 0


def test_context_budget_counts_leading_hits():
    assert hits_within(100, [hit("a", 0, 60), hit("a", 0, 40), hit("a", 0, 1)]) == 2


def test_separation():
    assert separation([3, 2], [1, 0]) == 1
    assert separation([1, 0], [1, 0]) == 0.5


def test_sample_questions_resolve_to_the_corpus():
    questions = load_questions(QUESTIONS, CORPUS)
    assert len({q.id for q in questions}) == len(questions) >= 40
    assert {q.kind for q in questions} == {"direct", "paraphrase", "multi", "unanswerable"}


def test_label_that_is_not_in_the_corpus_is_an_error(tmp_path):
    row = {"id": "q", "kind": "direct", "question": "?"}
    row["relevant"] = [{"path": "handbook/leave.md", "quote": "no such text"}]
    (tmp_path / "q.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="found 0"):
        load_questions(tmp_path / "q.jsonl", CORPUS)


def test_retrieval_evaluation_covers_every_chunker_and_mode():
    questions = load_questions(QUESTIONS, CORPUS)
    chunkers = [FixedChunker(), StructureChunker()]
    runs = evaluate_retrieval(CORPUS, questions, chunkers, HashEmbedder())["runs"]
    assert len({(run["chunker"], run["mode"]) for run in runs}) == 6
    for run in runs:
        recalls = [run[f"recall@{k}"] for k in (1, 3, 5, 10)]
        assert recalls == sorted(recalls)
        assert 0 < recalls[0] <= recalls[-1] <= 1
        assert run["latency_ms_p95"] >= run["latency_ms_p50"] > 0


def test_answer_scores():
    target = Target("a.md", 10, 20)
    questions = [Question(f"yes{i}", "direct", "?", (target,)) for i in range(4)]
    questions += [Question(f"no{i}", "unanswerable", "?", ()) for i in range(2)]
    on_target = Citation("a.md", 15, 18, "xyz", "", None)
    elsewhere = Citation("a.md", 20, 25, "other", "", None)
    answers = {
        "yes0": Answer("answered", "x", (on_target,), rejected_citations=1),
        "yes1": Answer("answered", "x", (elsewhere, elsewhere)),
        "yes2": Answer("not_found"),
        "yes3": Answer("declined"),
        "no0": Answer("ungrounded"),
        "no1": Answer("declined"),
    }
    scores = score_answers(questions, answers)
    assert scores["citation_validity"] == 0.75
    assert scores["refusal_accuracy"] == 0.5
    assert scores["answerable_answered"] == 0.5
    assert scores["unanswerable_refused"] == 0.5
    assert scores["answers_citing_a_labelled_passage"] == 0.5


def test_answer_evaluation_asks_every_question():
    questions = load_questions(QUESTIONS, CORPUS)
    llm = ScriptedLLM(Reply("complete", (Segment(NOT_FOUND),)))
    scores = evaluate_answers(CORPUS, questions, StructureChunker(), HashEmbedder(), llm)
    assert len(llm.calls) == len(questions)
    assert (scores["unanswerable_refused"], scores["answerable_answered"]) == (1, 0)
    assert scores["citation_validity"] is None


def test_readme_shows_the_committed_results():
    results = json.loads((PROJECT / "eval" / "results.json").read_text())
    assert render_table(results) in (PROJECT / "README.md").read_text()
