"""Incident eval: 12 synthetic incidents, scored by code instead of another model.

    python -m evals.agent --no-llm --embedder lsa     search with the first error line, no model
    python -m evals.agent --embedder openai           the real agent, needs OPENAI_API_KEY

An incident passes when the stated cause has the expected terms, an accepted doc
is cited and needs_human is right. Keyword checks are blunt but free and
repeatable. Read the failures by hand before trusting a small change in score.
"""
import argparse
import json
import re
from pathlib import Path

from altbrain.agent import diagnose
from altbrain.corpus import build_docs_index, memory_client
from altbrain.embeddings import make_embedder
from altbrain.logs import LogStore
from altbrain.rerank import make_reranker
from altbrain.tools import Toolbox
from altbrain.tracing import Trace

HERE = Path(__file__).parent


def load_incidents():
    return [json.loads(line) for line in (HERE / "incidents.jsonl").read_text(encoding="utf-8").splitlines()]


def score(inc, d) -> dict:
    cause = d.root_cause.lower()
    checks = {
        "handover": d.needs_human == inc["needs_human"],
        "cause": inc["needs_human"] or all(any(re.search(r"\b" + re.escape(w), cause) for w in group) for group in inc["cause"]),
        "docs": inc["needs_human"] or any(s["source"] in inc["docs"] for s in d.sources),
    }
    return {**checks, "passed": all(checks.values())}


def run_agent(tools, llm):
    rows = []
    for inc in load_incidents():
        d = diagnose(f"{inc['alert']} (service: {inc['service']}, date: 2026-12-01)", tools, llm, Trace(inc["id"]))
        rows.append({"id": inc["id"], **score(inc, d), "cost_usd": d.usage["cost_usd"], "ms": d.usage["ms"],
                     "tool_calls": d.usage["tool_calls"], "root_cause": d.root_cause, "missing": d.missing})
    return rows


def run_no_llm(tools):
    """Baseline: paste the first error line into search. Can only find a doc, not name a cause."""
    rows = []
    for inc in load_incidents():
        first = tools.call("query_logs", {"service": inc["service"], "level": "ERROR", "limit": 1})[0]["message"]
        sources = [h["source"] for h in tools.call("search_docs", {"query": first})]
        rows.append({"id": inc["id"], "in_scope": not inc["needs_human"],
                     "docs_top1": sources[0] in inc["docs"], "docs_top5": any(s in inc["docs"] for s in sources)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="lsa", choices=["lsa", "openai", "local"])
    ap.add_argument("--reranker", default="none", choices=["none", "cross-encoder"])
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "sparse"])
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()
    index = build_docs_index(memory_client(), make_embedder(args.embedder), make_reranker(args.reranker))
    tools = Toolbox(index, LogStore(), args.mode)
    if args.no_llm:
        rows = [r for r in run_no_llm(tools) if r["in_scope"]]
        for r in rows:
            print(f"{r['id']}  top1={r['docs_top1']!s:5}  top5={r['docs_top5']}")
        print(f"\nright doc first: {sum(r['docs_top1'] for r in rows)}/{len(rows)}   "
              f"in top 5: {sum(r['docs_top5'] for r in rows)}/{len(rows)}")
    else:
        from dotenv import load_dotenv
        load_dotenv()
        from altbrain.llm import OpenAIChat
        rows = run_agent(tools, OpenAIChat())
        for r in rows:
            print(f"{r['id']}  {'PASS' if r['passed'] else 'FAIL'}  handover={r['handover']!s:5} cause={r['cause']!s:5} "
                  f"docs={r['docs']!s:5} tools={r['tool_calls']}  {(r['root_cause'] + ' ' + r['missing'])[:120]}")
        costs = [r["cost_usd"] for r in rows]
        avg = "unknown" if None in costs else f"${sum(costs) / len(costs):.4f}"
        print(f"\npassed {sum(r['passed'] for r in rows)}/{len(rows)}   average cost {avg}")
        out = HERE / "results"
        out.mkdir(exist_ok=True)
        (out / "agent.json").write_text(json.dumps(rows, indent=2) + "\n")
