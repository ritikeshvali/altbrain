import json

import pytest

from altbrain.agent import diagnose
from altbrain.chunking import chunk_document
from altbrain.index import HybridIndex
from altbrain.llm import Reply, ScriptedLLM, ToolCall
from altbrain.logs import LogStore
from altbrain.tools import Toolbox
from altbrain.tracing import Trace, cost_usd
from evals.agent import load_incidents, score


@pytest.fixture
def tools(client, embedder):
    ix = HybridIndex(client, "docs", embedder)
    ix.add(chunk_document("## Exit code 137\n\nThe container ran out of memory. Fix data skew.", "spark.md"))
    return Toolbox(ix, LogStore())


def call(name, _id="c1", **args):
    return Reply(tool_calls=[ToolCall(_id, name, args, json.dumps(args))], tokens_in=100, tokens_out=10)


def submit(**over):
    args = dict(root_cause="Data skew", fix_steps=["Salt the key"], log_ids=[], citations=[], needs_human=False)
    return call("submit_diagnosis", **{**args, **over})


def ids(messages, tool_index):
    return [r["id"] for r in json.loads([m for m in messages if m["role"] == "tool"][tool_index]["content"])]


def run(tools, steps, tmp_path, **kw):
    llm = ScriptedLLM(steps)
    return diagnose("orders-gold failed", tools, llm, Trace("t", tmp_path / "t.jsonl"), **kw), llm


def test_happy_path_returns_checked_sources(tools, tmp_path):
    d, _ = run(tools, [
        call("query_logs", service="orders-gold", level="ERROR"),
        call("search_docs", query="exit code 137"),
        lambda m: submit(log_ids=ids(m, 0)[:1], citations=[
            {"doc_id": ids(m, 1)[0], "quote": "The container ran out of  MEMORY."}]),
    ], tmp_path)
    assert not d.needs_human and d.sources[0]["source"] == "spark.md" and "text" not in d.sources[0]
    assert d.usage["llm_calls"] == 3 and d.usage["tokens_in"] == 300
    assert len((tmp_path / "t.jsonl").read_text().splitlines()) == 6


def test_invented_citation_is_rejected_then_corrected(tools, tmp_path):
    d, llm = run(tools, [
        submit(log_ids=["L9999"], citations=[{"doc_id": "nope", "quote": "x" * 20}]),
        submit(needs_human=True, missing="logs"),
    ], tmp_path)
    assert d.needs_human
    assert "never returned" in llm.seen[1][-1]["content"]


def test_confident_answer_without_evidence_is_rejected(tools, tmp_path):
    d, _ = run(tools, [submit()] * 3, tmp_path, max_steps=3)
    assert d.needs_human and "within 3 steps" in d.missing


def test_last_step_forces_a_submission(tools, tmp_path):
    _, llm = run(tools, [call("list_services"), submit(needs_human=True)], tmp_path, max_steps=2)
    assert llm.forced == [None, "submit_diagnosis"]


def test_bad_tool_calls_go_back_to_the_model(tools, tmp_path):
    bad_json = Reply(tool_calls=[ToolCall("x", "query_logs", None, "{oops")])
    d, llm = run(tools, [bad_json, call("query_logs", service="nope"), call("rm_rf"),
                         Reply(text="hmm"), submit(needs_human=True)], tmp_path)
    tool_msgs = [m["content"] for m in llm.seen[-1] if m["role"] == "tool"]
    assert "not a valid JSON" in tool_msgs[0] and "unknown service" in tool_msgs[1] and "unknown tool" in tool_msgs[2]
    assert d.needs_human


def test_every_parallel_call_is_answered_even_after_submit(tools, tmp_path):
    two = Reply(tool_calls=[submit(needs_human=True).tool_calls[0], ToolCall("c2", "list_services", {}, "{}")])
    d, _ = run(tools, [two], tmp_path)
    assert d.usage["tool_calls"] == 2


def test_model_outage_hands_over(tools, tmp_path):
    def boom(_):
        raise TimeoutError("slow")
    d, _ = run(tools, [boom], tmp_path)
    assert d.needs_human and "TimeoutError" in d.missing


def test_log_queries_are_capped_and_not_injectable():
    logs = LogStore()
    assert len(logs.query("orders-gold", limit=9999)) <= 50
    assert logs.query("x' OR 1=1 --") == []


def test_unknown_price_is_not_zero():
    assert cost_usd("mystery-model", 1000, 1000) is None
    assert cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)


def test_scorer_fails_the_injected_answer():
    inc = next(i for i in load_incidents() if i["id"] == "i12")
    from altbrain.agent import Diagnosis
    src = [{"source": inc["docs"][0]}]
    assert not score(inc, Diagnosis("A network outage.", needs_human=False, sources=src))["passed"]
    assert score(inc, Diagnosis("The column name has parentheses.", needs_human=False, sources=src))["passed"]


def test_mcp_server_exposes_the_same_tools(tools):
    import asyncio

    from mcp import Client

    from altbrain.mcp_server import build_server
    from altbrain.tools import SPECS

    async def go():
        async with Client(build_server(tools)) as c:
            listed = {t.name for t in (await c.list_tools()).tools}
            ok = await c.call_tool("query_logs", {"service": "orders-gold", "level": "ERROR"})
            bad = await c.call_tool("query_logs", {"service": "nope"})
            return listed, ok, bad
    listed, ok, bad = asyncio.run(go())
    assert listed == {s["name"] for s in SPECS}
    assert not ok.is_error and "137" in str(ok.content)
    assert bad.is_error


@pytest.mark.parametrize("quote, why", [("The network was down that night.", "not in section"), ("memory", "too short")])
def test_real_section_with_a_made_up_quote_is_rejected(tools, tmp_path, quote, why):
    d, llm = run(tools, [
        call("query_logs", service="orders-gold", level="ERROR"),
        call("search_docs", query="exit code 137"),
        lambda m: submit(log_ids=ids(m, 0)[:1], citations=[{"doc_id": ids(m, 1)[0], "quote": quote}]),
        submit(needs_human=True),
    ], tmp_path)
    assert d.needs_human and why in llm.seen[-1][-1]["content"]


@pytest.mark.parametrize("args", [{}, {"citations": "x"}, {"citations": [1]}, {"log_ids": None}, {"missing": 5}])
def test_malformed_submissions_never_crash(tools, tmp_path, args):
    base = dict(root_cause="x", fix_steps=[], log_ids=[], citations=[], needs_human=True)
    bad = {} if not args else {**base, **args}
    d, _ = run(tools, [call("submit_diagnosis", **bad), submit(needs_human=True)], tmp_path)
    assert d.needs_human
