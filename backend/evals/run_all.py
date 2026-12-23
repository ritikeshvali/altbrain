"""Run every eval with real models and write evals/results/REPORT.md.

    python -m evals.run_all                 about 70 questions and incidents
    python -m evals.run_all --cheap         gpt-4o-mini instead of gpt-4o

Needs OPENAI_API_KEY. Picks the best retrieval mode from the measured numbers
first, then runs the answer and incident evals in that mode.
"""
import argparse
import asyncio
import importlib.util
import json
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from altbrain.corpus import build_docs_index, memory_client
from altbrain.embeddings import make_embedder
from altbrain.llm import OpenAIChat
from altbrain.logs import LogStore
from altbrain.rerank import make_reranker
from altbrain.tools import Toolbox
from altbrain.tracing import TRACE_FILE
from evals import agent, answers, retrieval
from query_router import QueryRouter

OUT = Path(__file__).parent / "results"
MODES = {"sections, dense": "dense", "sections, bm25": "sparse", "sections, hybrid": "hybrid"}


def best_mode(configs: dict) -> str:
    """Highest recall@5, then MRR."""
    return MODES[max(MODES, key=lambda n: (configs[n]["recall@5"], configs[n]["mrr@10"]))]


def ask_cost(since: int) -> str:
    spans = [json.loads(s) for s in TRACE_FILE.read_text(encoding="utf-8").splitlines()[since:]]
    costs = [s.get("cost_usd") for s in spans if s["run"] == "ask"]
    return "unknown" if not costs or None in costs else f"${sum(costs) / len(costs):.4f}"


def report(ret, mode, ans, inc, ask_usd, models) -> str:
    lines = [f"# Eval report, {date.today()}", "",
             f"Embedder `{ret['embedder']}`, reranker `{ret['reranker']}`, answers `{models[0]}`, agent `{models[1]}`.", "",
             f"## Retrieval ({ret['questions']} questions)", "",
             "| Setup | recall@5 | 95% CI | recall@1 | MRR@10 |", "|---|---|---|---|---|"]
    for name, r in ret["configs"].items():
        lines.append(f"| {name} | {r['recall@5']:.2f} | {r['ci95'][0]:.2f} to {r['ci95'][1]:.2f} | {r['recall@1']:.2f} | {r['mrr@10']:.2f} |")
    lines += ["", f"Best mode: `RETRIEVAL_MODE={mode}`. Used below.", "", "## Answers", "", "| Check | Result |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in answers.summarize(ans).items()]
    lines += [f"| average cost per question | {ask_usd} |", "", "Failed: " + (", ".join(r["id"] for r in ans if not r["passed"]) or "none")]
    costs = [r["cost_usd"] for r in inc]
    avg = "unknown" if None in costs else f"${sum(costs) / len(costs):.4f}"
    lines += ["", f"## Incidents: {sum(r['passed'] for r in inc)}/{len(inc)} passed, average cost {avg}", "",
              "| Incident | Pass | Hand-over right | Cause | Doc | Tool calls | What it said |", "|---|---|---|---|---|---|---|"]
    mark = lambda ok: "yes" if ok else "**no**"
    for r in inc:
        said = (r["root_cause"] + (f" (missing: {r['missing']})" if r["missing"] else "")).replace("|", "/").replace("\n", " ")
        lines.append(f"| {r['id']} | {mark(r['passed'])} | {mark(r['handover'])} | {mark(r['cause'])} | {mark(r['docs'])} | {r['tool_calls']} | {said[:160]} |")
    return "\n".join(lines) + "\n"


def main(embedder=None, router=None, llm=None):
    kind = embedder or "openai"
    rerank = "cross-encoder" if importlib.util.find_spec("sentence_transformers") else "none"
    print(f"1/3 retrieval (reranker: {rerank})")
    ret = retrieval.run(kind, rerank)
    retrieval.print_table(ret)
    mode = best_mode(ret["configs"])
    docs = build_docs_index(memory_client(), make_embedder(kind), make_reranker(rerank), name="run-all")

    print(f"\n2/3 answers (mode: {mode})")
    router = router or QueryRouter(os.environ["OPENAI_API_KEY"])
    since = len(TRACE_FILE.read_text(encoding="utf-8").splitlines()) if TRACE_FILE.exists() else 0
    ans = asyncio.run(answers.run(docs, router, mode))

    print("3/3 incidents")
    llm = llm or OpenAIChat()
    inc = agent.run_agent(Toolbox(docs, LogStore(), mode), llm)

    OUT.mkdir(exist_ok=True)
    (OUT / f"{kind}{'-rerank' if rerank != 'none' else ''}.json").write_text(json.dumps(ret, indent=2) + "\n")
    (OUT / "answers.json").write_text(json.dumps(ans, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "agent.json").write_text(json.dumps(inc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    text = report(ret, mode, ans, inc, ask_cost(since), (router.model, llm.model))
    (OUT / "REPORT.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\nSaved to {OUT / 'REPORT.md'}")
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cheap", action="store_true")
    args = ap.parse_args()
    load_dotenv()
    if args.cheap:
        os.environ["ASK_MODEL"] = os.environ["AGENT_MODEL"] = "gpt-4o-mini"
    main()
