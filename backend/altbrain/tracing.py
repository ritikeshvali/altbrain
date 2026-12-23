"""One JSON line per step: what ran, how long it took, what it cost.

    python -m altbrain.tracing            summary of traces/traces.jsonl
    python -m altbrain.tracing <trace_id> every step of one run
"""
import json
import sys
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from . import DATA_DIR

TRACE_FILE = DATA_DIR / "traces" / "traces.jsonl"

# USD per 1M tokens (input, output). Check against the provider's price page before quoting costs.
PRICES = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float | None:
    if model not in PRICES:
        return None   # unknown price is reported as unknown, never as zero
    p_in, p_out = PRICES[model]
    return (tokens_in * p_in + tokens_out * p_out) / 1_000_000


class Trace:
    def __init__(self, name: str, path: Path | None = None):
        self.id, self.name, self.path = uuid.uuid4().hex[:12], name, Path(path or TRACE_FILE)
        self.spans: list[dict] = []

    @contextmanager
    def span(self, kind: str, name: str, **attrs):
        span = {"trace": self.id, "run": self.name, "kind": kind, "name": name, "ts": time.time(), **attrs}
        start = time.perf_counter()
        try:
            yield span
        except Exception as e:
            span["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            span["ms"] = round((time.perf_counter() - start) * 1000, 1)
            self.spans.append(span)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(span, ensure_ascii=False, default=str) + "\n")

    def totals(self) -> dict:
        llm = [s for s in self.spans if s["kind"] == "llm"]
        costs = [s.get("cost_usd") for s in llm]
        return {
            "llm_calls": len(llm), "tool_calls": sum(s["kind"] == "tool" for s in self.spans),
            "tokens_in": sum(s.get("tokens_in", 0) for s in llm),
            "tokens_out": sum(s.get("tokens_out", 0) for s in llm),
            "cost_usd": None if None in costs else round(sum(costs), 6),
            "ms": round(sum(s["ms"] for s in self.spans), 1),
        }


def main():
    if not TRACE_FILE.exists():
        sys.exit("no traces yet")
    spans = [json.loads(line) for line in TRACE_FILE.read_text(encoding="utf-8").splitlines()]
    if len(sys.argv) > 1:
        for s in spans:
            if s["trace"] == sys.argv[1]:
                extra = {k: v for k, v in s.items() if k not in {"trace", "run", "kind", "name", "ts", "ms"}}
                print(f"{s['kind']:5} {s['name']:18} {s['ms']:>9.1f} ms  {json.dumps(extra, ensure_ascii=False)[:300]}")
        return
    runs = defaultdict(list)
    for s in spans:
        runs[s["trace"]].append(s)
    print(f"{'trace':14}{'run':14}{'steps':>6}{'ms':>10}{'tokens':>9}{'usd':>10}")
    for tid, ss in runs.items():
        tokens = sum(s.get("tokens_in", 0) + s.get("tokens_out", 0) for s in ss)
        costs = [s.get("cost_usd") for s in ss if s["kind"] == "llm"]
        usd = "unknown" if None in costs else f"{sum(costs):.5f}"
        print(f"{tid:14}{ss[0]['run']:14}{len(ss):>6}{sum(s['ms'] for s in ss):>10.0f}{tokens:>9}{usd:>10}")


if __name__ == "__main__":
    main()
