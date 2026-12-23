"""The tools, defined once and used by both the agent and the MCP server.
All of them only read. Nothing here can restart, change or delete anything."""
from .index import HybridIndex
from .logs import LogStore

SPECS = [
    {"name": "list_services",
     "description": "List every service that has logs, with line and error counts and the time range covered.",
     "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "query_logs",
     "description": "Read log lines for one service, oldest first. Start with level=ERROR, then widen to see "
                    "what happened just before. Returns at most 50 lines.",
     "parameters": {"type": "object", "properties": {
         "service": {"type": "string", "description": "Exact name from list_services"},
         "level": {"type": "string", "enum": ["INFO", "WARN", "ERROR"]},
         "contains": {"type": "string", "description": "Case-insensitive text to match"},
         "since": {"type": "string", "description": "ISO time, inclusive, e.g. 2026-12-01T02:00:00Z"},
         "until": {"type": "string", "description": "ISO time, inclusive"},
         "limit": {"type": "integer", "minimum": 1, "maximum": 50}},
         "required": ["service"], "additionalProperties": False}},
    {"name": "search_docs",
     "description": "Search the Microsoft Fabric docs for causes and fixes. Put the exact error code in the query "
                    "when you have one. Returns the 5 best sections, each with an id to cite.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}},
]


class Toolbox:
    def __init__(self, index: HybridIndex, logs: LogStore, mode: str = "hybrid"):
        self.index, self.logs, self.mode = index, logs, mode

    def call(self, name: str, args: dict):
        if name == "list_services":
            return self.logs.services()
        if name == "query_logs":
            known = {s["service"] for s in self.logs.services()}
            if args.get("service") not in known:
                raise ValueError(f"unknown service {args.get('service')!r}. Known: {', '.join(sorted(known))}")
            return self.logs.query(**args)
        if name == "search_docs":
            query = str(args.get("query", "")).strip()
            if not query:
                raise ValueError("query is empty")
            return [{"id": h.id, "source": h.source, "section": f"{h.title} > {h.heading}".rstrip(" >"),
                     "text": h.body} for h in self.index.search(query, k=5, mode=self.mode)]
        raise ValueError(f"unknown tool {name!r}")
