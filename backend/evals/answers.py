"""Answer eval: does /ask answer what the docs cover and refuse what they don't?

    python -m evals.answers --embedder openai         needs OPENAI_API_KEY

Scored by code:
  answerable    pass = no refusal, and at least one cited source holds the evidence sentence
  unanswerable  pass = the exact refusal line
It checks citations, not wording, so read a sample of the answers as well.
"""
import argparse
import asyncio
import json
import re
from pathlib import Path

from altbrain.corpus import build_docs_index, memory_client
from altbrain.embeddings import make_embedder
from altbrain.rerank import make_reranker
from evals.retrieval import first_hit, load_golden
from query_router import REFUSAL, QueryRouter

HERE = Path(__file__).parent


def cited(answer: str) -> set[int]:
    """[Source 1], [Source 1, 3] and [Source 1, Source 3] all count."""
    return {int(n) for group in re.findall(r"\[Sources?\s([^\]]*)\]", answer) for n in re.findall(r"\d+", group)}


def score(item, answer, hits) -> dict:
    refused = REFUSAL.lower().rstrip(".") in answer.lower().replace("’", "'")
    if not item["answers"]:
        return {"passed": refused, "refused": refused, "retrieved": False}
    grounded = any(first_hit([hits[n - 1]], item) for n in cited(answer) if 1 <= n <= len(hits))
    return {"passed": grounded and not refused, "refused": refused, "retrieved": first_hit(hits, item) is not None}


async def run(index, router, mode, limit=None):
    gate = asyncio.Semaphore(4)

    async def one(item):
        async with gate:
            hits = index.search(item["question"], k=5, mode=mode)
            context = [{"source": f"{h.source} > {h.heading}", "collection": "docs", "content": h.body} for h in hits]
            answer = "".join([p async for p in router.synthesize_answer(item["question"], context)])
            return {"id": item["id"], "category": item["category"], **score(item, answer, hits), "answer": answer}
    return await asyncio.gather(*(one(i) for i in load_golden()[:limit]))


def summarize(rows) -> dict:
    yes = [r for r in rows if r["category"] != "unanswerable"]
    no = [r for r in rows if r["category"] == "unanswerable"]
    return {
        "answered with the right source": f"{sum(r['passed'] for r in yes)}/{len(yes)}",
        "wrongly refused although the evidence was retrieved": f"{sum(r['refused'] and r['retrieved'] for r in yes)}/{len(yes)}",
        "correctly refused": f"{sum(r['passed'] for r in no)}/{len(no)}",
    }


if __name__ == "__main__":
    import os

    from dotenv import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="openai", choices=["lsa", "openai", "local"])
    ap.add_argument("--reranker", default="none", choices=["none", "cross-encoder"])
    ap.add_argument("--mode", default=os.getenv("RETRIEVAL_MODE", "hybrid"), choices=["hybrid", "dense", "sparse"])
    args = ap.parse_args()
    index = build_docs_index(memory_client(), make_embedder(args.embedder), make_reranker(args.reranker))
    rows = asyncio.run(run(index, QueryRouter(os.environ["OPENAI_API_KEY"]), args.mode))
    for r in rows:
        if not r["passed"]:
            print(f"FAIL {r['id']} refused={r['refused']} retrieved={r['retrieved']}  {r['answer'][:110]!r}")
    for k, v in summarize(rows).items():
        print(f"{k}: {v}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "answers.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
