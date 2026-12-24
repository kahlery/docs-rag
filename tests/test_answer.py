import pytest
from conftest import ScriptedLLM

from docs_rag.answer import ask
from docs_rag.llm import NOT_FOUND, RawCitation, Reply, Segment

QUESTION = "How hot should green tea be?"
QUOTE = "green tea at 80 degrees"


def citing(quote: str, /, **changes) -> ScriptedLLM:
    """A model that cites the quote in the passage that contains it, with some fields wrong."""

    def reply(question, passages):
        number = next(i for i, p in enumerate(passages) if quote in p.text)
        start = passages[number].text.index(quote)
        fields = {"passage": number, "start": start, "end": start + len(quote), "quote": quote}
        return Reply("complete", (Segment("80 degrees.", (RawCitation(**fields | changes),)),))

    return ScriptedLLM(reply)


def test_citation_resolves_to_the_source_file(searcher, folder):
    answer = ask(QUESTION, searcher, citing(QUOTE))
    assert (answer.status, answer.text) == ("answered", "80 degrees.[1]")
    (citation,) = answer.citations
    assert (citation.path, citation.heading) == ("tea.md", "Tea > Green tea")
    assert (folder / "tea.md").read_text()[citation.start : citation.end] == QUOTE


@pytest.mark.parametrize(
    "changes",
    [
        {"quote": "green tea at 95 degrees"},
        {"start": 0},
        {"end": 10_000},
        {"start": -5},
        {"passage": 99},
        {"passage": -1},
    ],
)
def test_wrong_citations_are_rejected_and_the_answer_withheld(searcher, changes):
    answer = ask(QUESTION, searcher, citing(QUOTE, **changes))
    assert (answer.status, answer.text, answer.rejected_citations) == ("ungrounded", "", 1)


def test_citation_is_rejected_when_the_file_changed_after_indexing(searcher, folder):
    (folder / "tea.md").write_text("# Tea\n\nNow about something else.\n")
    assert ask(QUESTION, searcher, citing(QUOTE)).status == "ungrounded"


def test_answer_without_citations_is_withheld(searcher):
    llm = ScriptedLLM(Reply("complete", (Segment("Probably 80 degrees."),)))
    assert ask(QUESTION, searcher, llm).status == "ungrounded"


def test_model_can_say_that_the_documents_lack_the_answer(searcher):
    llm = ScriptedLLM(Reply("complete", (Segment(f"{NOT_FOUND}\n"),)))
    assert ask("Who invented tea?", searcher, llm).status == "not_found"


def test_nothing_retrieved_means_no_model_call(searcher):
    llm = ScriptedLLM(Reply("complete"))
    assert ask("zebra", searcher, llm, mode="bm25").status == "not_found"
    assert llm.calls == []


@pytest.mark.parametrize("outcome", ["declined", "incomplete"])
def test_partial_text_of_unfinished_replies_is_not_shown(searcher, outcome):
    answer = ask(QUESTION, searcher, ScriptedLLM(Reply(outcome, (Segment("80 deg"),), "why")))
    assert (answer.status, answer.text, answer.detail) == (outcome, "", "why")
