"""The scorers decide what we believe, so they get tests of their own."""
import json

from altbrain.index import Hit
from altbrain.llm import Reply, ToolCall
from evals import answers, run_all
from evals.retrieval import load_golden

ITEM = {"answers": [{"source": "a.md", "evidence": "expire after 24 hours"}]}
HITS = [Hit("1", "b.md", "", "", "other", 1), Hit("2", "a.md", "", "", "Jobs expire after 24 hours.", 1)]


def test_answer_scoring():
    ok = lambda text, item=ITEM: answers.score(item, text, HITS)["passed"]
    assert ok("After 24 hours [Source 2].") and ok("Yes [Source 1, 2]") and ok("Yes [Source 1, Source 2]")
    assert not ok("After 24 hours [Source 1].")            # cites the wrong section
    assert not ok("After 24 hours.")                       # no citation
    assert not ok("After 24 hours [Source 9].")            # source does not exist
    assert not ok(answers.REFUSAL)
    assert ok(answers.REFUSAL.replace("'", "’"), {"answers": []})
    assert not ok("Probably Bob [Source 1]", {"answers": []})


class OracleRouter:
    """Answers from the evidence when it can see it, otherwise refuses."""
    model = "oracle"

    async def synthesize_answer(self, question, context, extra=None):
        item = next(g for g in load_golden() if g["question"] == question)
        n = next((i for i, c in enumerate(context, 1) if any(c["source"].startswith(a["source"]) for a in item["answers"])), None)
        yield f"Yes [Source {n}]" if n else answers.REFUSAL


class HandOver:
    model = "scripted"

    def complete(self, messages, tools, force_tool=None):
        args = dict(root_cause="unknown", fix_steps=[], log_ids=[], citations=[], needs_human=True)
        return Reply(tool_calls=[ToolCall("1", "submit_diagnosis", args)])


def test_full_run_writes_a_report(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "OUT", tmp_path)
    monkeypatch.setattr(run_all, "ask_cost", lambda since: "unknown")
    monkeypatch.setattr(run_all.importlib.util, "find_spec", lambda name: None)
    text = run_all.main("lsa", OracleRouter(), HandOver())
    assert "correctly refused | 8/8" in text
    assert "1/12 passed" in text                           # always handing over only solves i11
    assert len(json.loads((tmp_path / "answers.json").read_text())) == 58
