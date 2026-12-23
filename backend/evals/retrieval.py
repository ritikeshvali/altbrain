"""Retrieval eval: does the chunk holding the answer reach the top 5?

    python -m evals.retrieval --embedder lsa                      offline, what CI runs
    python -m evals.retrieval --embedder openai                   needs OPENAI_API_KEY, about 1 cent
    python -m evals.retrieval --embedder openai --reranker cross-encoder
    python -m evals.retrieval --embedder lsa --gate               exit 1 on a regression

A question counts as answered when one retrieved chunk comes from an accepted
document AND contains that document's evidence sentence. Labels are sentences,
not chunk ids, so the same questions score every chunker fairly. Some facts are
stated in more than one doc, so a question can have several accepted answers.
"""
import argparse
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

from altbrain.chunking import fixed_window_chunks
from altbrain.corpus import build_docs_index, chunk_docs, memory_client
from altbrain.embeddings import make_embedder
from altbrain.rerank import make_reranker

HERE = Path(__file__).parent
K = 5
TOLERANCE = 0.02   # one question out of 50


def load_golden():
    return [json.loads(line) for line in (HERE / "golden.jsonl").read_text(encoding="utf-8").splitlines()]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


def first_hit(hits, item) -> int | None:
    for rank, h in enumerate(hits, start=1):
        text = _norm(f"{h.title} {h.heading} {h.body}")
        if any(h.source == a["source"] and _norm(a["evidence"]) in text for a in item["answers"]):
            return rank
    return None


def bootstrap_ci(values, rounds=2000):
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def evaluate(index, golden, mode, rerank):
    ranks, ms = [], []
    for item in golden:
        t = time.perf_counter()
        hits = index.search(item["question"], k=10, mode=mode, rerank=rerank)
        ms.append((time.perf_counter() - t) * 1000)
        ranks.append(first_hit(hits, item))
    found = [1.0 if r and r <= K else 0.0 for r in ranks]
    by_cat = {}
    for item, f in zip(golden, found):
        by_cat.setdefault(item["category"], []).append(f)
    lo, hi = bootstrap_ci(found)
    return {
        "recall@5": round(statistics.mean(found), 3), "ci95": [round(lo, 3), round(hi, 3)],
        "recall@1": round(statistics.mean(1.0 if r == 1 else 0.0 for r in ranks), 3),
        "mrr@10": round(statistics.mean(1 / r if r else 0.0 for r in ranks), 3),
        "by_category": {c: round(statistics.mean(v), 3) for c, v in by_cat.items()},
        "p50_ms": round(statistics.median(ms), 1),
        "missed": [i["id"] for i, f in zip(golden, found) if not f],
    }


def run(embedder_kind, reranker_kind):
    golden = [g for g in load_golden() if g["category"] != "unanswerable"]
    client, reranker = memory_client(), make_reranker(reranker_kind)
    v1 = build_docs_index(client, make_embedder(embedder_kind), chunker=fixed_window_chunks, name="v1-chunks")
    v2 = build_docs_index(client, make_embedder(embedder_kind), reranker, chunker=chunk_docs, name="v2-chunks")
    rows = {
        "v1: fixed chunks, dense": evaluate(v1, golden, "dense", False),
        "sections, dense": evaluate(v2, golden, "dense", False),
        "sections, bm25": evaluate(v2, golden, "sparse", False),
        "sections, hybrid": evaluate(v2, golden, "hybrid", False),
    }
    if reranker:
        rows["sections, hybrid, rerank"] = evaluate(v2, golden, "hybrid", True)
    return {"embedder": v2.embedder.name, "reranker": reranker.name if reranker else None,
            "questions": len(golden), "configs": rows}


def print_table(result):
    cats = list(next(iter(result["configs"].values()))["by_category"])
    print(f"\nembedder={result['embedder']}  reranker={result['reranker']}  n={result['questions']}\n")
    print(f"{'config':28}{'recall@5':>10}{'95% CI':>16}{'recall@1':>10}{'mrr@10':>8}"
          + "".join(f"{c:>9}" for c in cats) + f"{'p50 ms':>8}")
    for name, r in result["configs"].items():
        ci = f"{r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}"
        print(f"{name:28}{r['recall@5']:>10.2f}{ci:>16}{r['recall@1']:>10.2f}{r['mrr@10']:>8.2f}"
              + "".join(f"{r['by_category'][c]:>9.2f}" for c in cats) + f"{r['p50_ms']:>8.1f}")


def gate(result) -> bool:
    """Fail when the shipped config drops more than one question below the saved baseline."""
    baseline = json.loads((HERE / "baseline.json").read_text())
    name, floor = baseline["config"], baseline["recall@5"] - TOLERANCE
    now = result["configs"][name]["recall@5"]
    ok = now >= floor - 1e-9
    print(f"\ngate: {name} recall@5 {now:.2f}, floor {floor:.2f}: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="lsa", choices=["lsa", "openai", "local"])
    ap.add_argument("--reranker", default="none", choices=["none", "cross-encoder"])
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--save", action="store_true", help="write evals/results/<embedder>.json")
    args = ap.parse_args()
    result = run(args.embedder, args.reranker)
    print_table(result)
    if args.save:
        out = HERE / "results"
        out.mkdir(exist_ok=True)
        suffix = "-rerank" if args.reranker != "none" else ""
        (out / f"{args.embedder}{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.gate and not gate(result):
        sys.exit(1)
