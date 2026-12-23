"""Embedding providers behind one small interface.

openai  text-embedding-3-small. Default for the app.
local   bge-small through sentence-transformers. Free, needs one model download.
lsa     TF-IDF + SVD. No network and no key, so CI and tests use it. It is a weak
        semantic model: use it to catch regressions, not to judge final quality.
"""
import os
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class OpenAIEmbedder:
    def __init__(self, api_key: str | None = None, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        self.model = model
        self.name = f"openai:{model}"
        self.tokens = 0

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 100):
            res = self.client.embeddings.create(model=self.model, input=texts[i:i + 100])
            self.tokens += res.usage.total_tokens
            out.extend(d.embedding for d in res.data)
        return np.asarray(out, dtype=np.float32)

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


class LocalEmbedder:
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)
        self.name = f"local:{model}"

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32)

    def embed_query(self, text):
        return self.model.encode(self.QUERY_PREFIX + text, normalize_embeddings=True)


class LSAEmbedder:
    """Must be fitted on the corpus first, so it suits a fixed corpus only."""

    def __init__(self, dims: int = 256):
        self.dims, self.name, self._pipe = dims, f"lsa:{dims}", None

    def embed_documents(self, texts):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer
        dims = min(self.dims, max(2, len(texts) - 1))
        self._pipe = make_pipeline(
            TfidfVectorizer(sublinear_tf=True, stop_words="english", max_features=40_000),
            TruncatedSVD(dims, random_state=0), Normalizer(copy=False))
        return self._pipe.fit_transform(texts).astype(np.float32)

    def embed_query(self, text):
        return self._pipe.transform([text])[0].astype(np.float32)


def make_embedder(kind: str | None = None, api_key: str | None = None) -> Embedder:
    kind = kind or os.getenv("EMBEDDER", "openai")
    if kind == "openai":
        return OpenAIEmbedder(api_key)
    if kind == "local":
        return LocalEmbedder()
    if kind == "lsa":
        return LSAEmbedder()
    raise ValueError(f"unknown embedder: {kind}")
