"""Wires the docs index, logs and agent together for the API. Built on first use."""
import os
import threading

from .agent import Diagnosis, diagnose
from .corpus import open_docs_index
from .llm import OpenAIChat
from .logs import LogStore
from .tools import Toolbox


class OnCall:
    def __init__(self, client, embedder, reranker=None, api_key: str | None = None, llm=None):
        self._args = (client, embedder, reranker)
        self._api_key, self._llm = api_key, llm
        self._tools: Toolbox | None = None
        self._lock = threading.Lock()

    def tools(self) -> Toolbox:
        with self._lock:   # two first requests must not both build the index
            if self._tools is None:
                self._tools = Toolbox(open_docs_index(*self._args), LogStore(),
                                      os.getenv("RETRIEVAL_MODE", "hybrid"))
            return self._tools

    def diagnose(self, alert: str) -> Diagnosis:
        return diagnose(alert, self.tools(), self._llm or OpenAIChat(self._api_key))
