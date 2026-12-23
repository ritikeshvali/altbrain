"""BM25 with an inverted index. Written out because it is short and the
tokenizer is the part that matters: error codes must survive intact."""
import math
import re
from collections import Counter, defaultdict

# Any script: runs of non-space, non-punctuation, so accents and Hindi vowel signs stay attached.
_TOKEN = re.compile(r"[^\s!-/:-@\[-`{-~।“”‘’–—…•]+(?:[._-][^\s!-/:-@\[-`{-~।“”‘’–—…•]+)*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STOP = set("a an and are as at be but by can do does for from has have how i if in into is it "
            "its my not of on or our that the their there this to was we what when where which "
            "why will with you your".split())


def tokenize(text: str) -> list[str]:
    """Emit each term whole, plus its parts.

    `Spark_System_ABFS_OperationFailed` matches exactly when pasted in full, and
    still matches a person who types "abfs operation failed".
    """
    out = []
    for raw in _TOKEN.findall(text):
        low = raw.lower()
        if low in _STOP:
            continue
        out.append(low)
        parts = [p.lower() for seg in re.split(r"[._-]", raw) for p in _CAMEL.findall(seg)]
        if len(parts) > 1:
            out.extend(p for p in parts if p not in _STOP and len(p) > 1)
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = []
        for i, doc in enumerate(docs):
            counts = Counter(tokenize(doc))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.n = len(docs)
        self.avg = (sum(self.lengths) / self.n) if self.n else 1.0

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            hits = self.postings.get(term)
            if not hits:
                continue
            idf = math.log(1 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda s: (-s[1], s[0]))[:k]
