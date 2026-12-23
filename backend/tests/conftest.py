import hashlib
import os
import sys
import tempfile
from pathlib import Path

os.environ["DATA_DIR"] = tempfile.mkdtemp()   # tests never write into the repo

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class HashEmbedder:
    """Tiny deterministic embedder: bag of words hashed into 256 buckets."""
    name = "test:hash"

    def embed_query(self, text):
        v = np.zeros(256, dtype=np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_documents(self, texts):
        return np.stack([self.embed_query(t) for t in texts])


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def client():
    from altbrain.corpus import memory_client
    c = memory_client()
    c.reset()
    return c
