"""The same read-only tools over MCP, for Claude, Cursor or Copilot.

    python -m altbrain.mcp_server        (stdio)
"""
import os

from mcp.server import MCPServer

from .corpus import open_docs_index, persistent_client
from .embeddings import make_embedder
from .logs import LogStore
from .rerank import make_reranker
from .tools import SPECS, Toolbox

_DOC = {s["name"]: s["description"] for s in SPECS}


def build_server(tools: Toolbox) -> MCPServer:
    server = MCPServer("altbrain-oncall")

    @server.tool(description=_DOC["list_services"])
    def list_services() -> list[dict]:
        return tools.call("list_services", {})

    @server.tool(description=_DOC["query_logs"])
    def query_logs(service: str, level: str | None = None, contains: str | None = None,
                   since: str | None = None, until: str | None = None, limit: int = 20) -> list[dict]:
        return tools.call("query_logs", {"service": service, "level": level, "contains": contains,
                                         "since": since, "until": until, "limit": limit})

    @server.tool(description=_DOC["search_docs"])
    def search_docs(query: str) -> list[dict]:
        return tools.call("search_docs", {"query": query})

    return server


def main():
    from dotenv import load_dotenv
    load_dotenv()
    index = open_docs_index(persistent_client(), make_embedder(), make_reranker())
    build_server(Toolbox(index, LogStore(), os.getenv("RETRIEVAL_MODE", "hybrid"))).run()


if __name__ == "__main__":
    main()
