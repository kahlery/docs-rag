import json
import os

import pytest
from conftest import ScriptedLLM

from docs_rag import cli
from docs_rag.llm import RawCitation, Reply, Segment


@pytest.fixture
def run(folder, db_path, capsys):
    def run(*arguments: str) -> tuple[int, str, str]:
        code = cli.main([*arguments, "--db", str(db_path)])
        return code, *capsys.readouterr()

    code, out, _ = run("index", str(folder), "--embedder", "hash:512")
    assert (code, out.startswith("2 added")) == (0, True)
    return run


def test_search_uses_the_embedder_of_the_index(run):
    code, out, _ = run("search", "steep green tea", "-k", "1", "--mode", "vector")
    assert code == 0
    assert out.startswith("1. tea.md > Tea > Green tea")


def test_terminal_escape_codes_in_documents_are_not_printed(run, folder):
    (folder / "evil.txt").write_text("pwned \x1b[31m red")
    run("index", str(folder), "--embedder", "hash:512")
    _, out, _ = run("search", "pwned")
    assert "pwned" in out
    assert "\x1b" not in out


def test_changed_settings_are_reported(run, folder):
    code, _, err = run("index", str(folder), "--embedder", "hash:64")
    assert code == 1
    assert "hash:512 -> hash:64" in err


def test_ask_prints_answer_and_sources(run, monkeypatch):
    def reply(question, passages):
        start = passages[0].text.index("Steep")
        return Reply(
            "complete", (Segment("80 degrees", (RawCitation(0, start, start + 5, "Steep"),)),)
        )

    monkeypatch.setattr(cli, "ClaudeLLM", lambda model: ScriptedLLM(reply))
    code, out, _ = run("ask", "steep green tea degrees")
    assert code == 0
    assert "80 degrees[1]" in out
    assert '[1] tea.md > Tea > Green tea\n    "Steep"' in out


def test_missing_credentials_give_a_hint(run, monkeypatch, tmp_path):
    for name in [name for name in os.environ if name.startswith(("ANTHROPIC_", "XDG_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")  # Never the real API.
    code, _, err = run("ask", "tea")
    assert code == 1
    assert "ant auth login" in err


def test_eval_writes_results_without_calling_a_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "ClaudeLLM", None)
    out = tmp_path / "results.json"
    assert cli.main(["eval", "--embedder", "hash", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["answers"] is None
    assert "| structure:800 | hybrid |" in capsys.readouterr().out
