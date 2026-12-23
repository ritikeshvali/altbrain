"""The one place that talks to a chat model. Tests swap in ScriptedLLM."""
import json
import os
from dataclasses import dataclass, field


def sampling(model: str, temperature: float) -> dict:
    """Reasoning models reject a temperature, so only send one to the GPT-4 family."""
    return {"temperature": temperature} if model.startswith("gpt-4") else {}


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict | None          # None when the model sent invalid JSON
    raw: str = ""


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0


class OpenAIChat:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"], timeout=60, max_retries=2)
        self.model = model or os.getenv("AGENT_MODEL", "gpt-4o")

    def complete(self, messages: list[dict], tools: list[dict], force_tool: str | None = None) -> Reply:
        choice = {"type": "function", "function": {"name": force_tool}} if force_tool else "auto"
        res = self.client.chat.completions.create(
            model=self.model, messages=messages, **sampling(self.model, 0),
            tools=[{"type": "function", "function": t} for t in tools], tool_choice=choice)
        msg = res.choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            calls.append(ToolCall(c.id, c.function.name, args if isinstance(args, dict) else None,
                                  c.function.arguments or ""))
        return Reply(msg.content or "", calls, res.usage.prompt_tokens, res.usage.completion_tokens)


class ScriptedLLM:
    """Plays back fixed replies. A step can be a function of the messages so far."""
    model = "scripted"

    def __init__(self, steps):
        self.steps, self.seen, self.forced = list(steps), [], []

    def complete(self, messages, tools, force_tool=None):
        self.seen.append(json.loads(json.dumps(messages)))
        self.forced.append(force_tool)
        step = self.steps.pop(0)
        return step(messages) if callable(step) else step
