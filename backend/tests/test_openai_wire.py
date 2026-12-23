"""Checks what we send to and read from the OpenAI API, using canned HTTP replies."""
import asyncio
import json

import httpx
from openai import AsyncOpenAI, OpenAI

from altbrain.agent import SUBMIT
from altbrain.embeddings import OpenAIEmbedder
from altbrain.llm import OpenAIChat
from altbrain.tools import SPECS


def client(handler):
    return OpenAI(api_key="x", http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_chat_sends_tools_and_parses_calls():
    sent = {}

    def handler(req):
        sent.update(json.loads(req.content))
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "gpt-4o",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "query_logs", "arguments": '{"service": "s"}'}},
                    {"id": "b", "type": "function", "function": {"name": "query_logs", "arguments": '{"service": '}}]}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}})
    chat = OpenAIChat("x")
    chat.client = client(handler)
    r = chat.complete([{"role": "user", "content": "hi"}], [*SPECS, SUBMIT], "submit_diagnosis")
    assert [t["function"]["name"] for t in sent["tools"]][-1] == "submit_diagnosis"
    assert sent["tool_choice"]["function"]["name"] == "submit_diagnosis"
    assert r.tool_calls[0].args == {"service": "s"} and r.tool_calls[1].args is None
    assert (r.tokens_in, r.tokens_out) == (11, 7)


def test_embedder_batches_by_100():
    sizes = []

    def handler(req):
        texts = json.loads(req.content)["input"]
        sizes.append(len(texts))
        return httpx.Response(200, json={
            "object": "list", "model": "m", "usage": {"prompt_tokens": 1, "total_tokens": 1},
            "data": [{"object": "embedding", "index": i, "embedding": [0.0, 1.0]} for i in range(len(texts))]})
    e = OpenAIEmbedder("x")
    e.client = client(handler)
    assert e.embed_documents(["t"] * 250).shape == (250, 2) and sizes == [100, 100, 50]


def test_ask_streams_tokens():
    from query_router import QueryRouter

    usage = "data: " + json.dumps({"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o",
                                   "choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
                                                            "total_tokens": 1100}}) + "\n\n"

    def handler(req):
        assert json.loads(req.content)["stream_options"] == {"include_usage": True}
        part = lambda c: "data: " + json.dumps({
            "id": "1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o",
            "choices": [{"index": 0, "delta": {"content": c}, "finish_reason": None}]}) + "\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text=part("Hel") + part("lo") + usage + "data: [DONE]\n\n")
    router = QueryRouter("x")
    router.client = AsyncOpenAI(api_key="x", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def go():
        ctx = [{"source": "a.md", "collection": "academic", "content": "x"}]
        return [c async for c in router.synthesize_answer("q", ctx)]
    assert asyncio.run(go()) == ["Hel", "lo"]
    from altbrain.tracing import TRACE_FILE
    last = json.loads(TRACE_FILE.read_text().splitlines()[-1])
    assert last["run"] == "ask" and last["cost_usd"] == 0.0035


def test_no_context_costs_nothing():
    from query_router import REFUSAL, QueryRouter

    async def go():
        return [c async for c in QueryRouter("x").synthesize_answer("q", [])]
    assert asyncio.run(go()) == [REFUSAL]
