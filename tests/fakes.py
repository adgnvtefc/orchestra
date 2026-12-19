"""A scripted stand-in for the OpenAI client, so the agent loop can be tested without a model.

Responses are built as the openai SDK's *real* pydantic types (ChatCompletion), so
attribute access and model_dump() behave exactly as they do against oMLX.
"""

import copy
import itertools
import json

from openai._models import construct_type
from openai.pagination import SyncPage
from openai.types import Model
from openai.types.chat import ChatCompletion

from orchestra.policy import Policy, deny_all
from orchestra.providers import omlx

_ids = itertools.count(1)

# A policy for tests that don't care about approval: "allow" tools run, "ask" tools are refused.
NO_HUMAN = Policy(approver=deny_all)


def call(name: str, args: dict | str | None = None, call_id: str | None = None) -> dict:
    """One tool call as the model would send it. `args` may be a raw string, to simulate bad JSON."""
    arguments = args if isinstance(args, str) else json.dumps(args or {})
    return {
        "id": call_id or f"call_{next(_ids)}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def reply(
    content: str | None = None,
    tool_calls: list[dict] | None = None,
    reasoning: str | None = None,
    usage: dict | None = None,
) -> ChatCompletion:
    """One model response. With tool_calls, finish_reason is "tool_calls"; otherwise "stop".

    `usage`, if given, is the token-count block, e.g. {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}.
    """
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if reasoning is not None:
        message["reasoning_content"] = reasoning  # oMLX/Qwen's extra field
    return ChatCompletion.model_validate(
        {
            "id": f"resp_{next(_ids)}",
            "object": "chat.completion",
            "created": 0,
            "model": "fake-model",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop", "message": message}],
            **({"usage": usage} if usage else {}),
        }
    )


def failed(error: dict | None = None):
    """A 200 response whose body is only {"error": ...}, built the way the openai SDK builds it
    (choices is None). oMLX sends this when a call fails late, e.g. max_tokens ran out in the
    middle of a tool call. error=None: a body with neither choices nor an error."""
    body = {"error": error} if error is not None else {}
    return construct_type(type_=ChatCompletion, value=body)


INCOMPLETE_TOOL_CALL = {"message": "Model output contains an unrecoverable tool call.", "type": "server_error",
                        "param": None, "code": "incomplete_tool_call"}  # oMLX's own words (2026-11-21)


class FakeClient:
    """Mimics `client.chat.completions.create(**kwargs)`, returning scripted replies in order.

    A scripted item that's an exception is raised instead of returned.

    `requests` records a deep copy of every request's kwargs. A copy matters: the agent
    keeps appending to the same `messages` list, so without it every recorded request
    would show the final conversation instead of what was actually sent at that step.
    """

    # What a real client also has, for code that asks (the gateway checks keys against
    # api_key, and makes sure base_url isn't itself).
    api_key = "test-key"
    base_url = "http://127.0.0.1:8000/v1"

    def __init__(self, replies, models=("fake-model",)):
        self._replies = iter(replies)
        self.requests: list[dict] = []
        self.chat = self
        self.completions = self
        self.models = _FakeModels(models)

    def create(self, **kwargs) -> ChatCompletion:
        self.requests.append(copy.deepcopy(kwargs))
        try:
            item = next(self._replies)
        except StopIteration:
            raise AssertionError(f"model called more times than scripted ({len(self.requests)} calls)") from None
        if isinstance(item, BaseException):  # script a failure, e.g. the server going away
            raise item
        return item


class _FakeModels:
    """client.models: list() returns the model list as the SDK's real type. An exception
    given instead of names is raised, as from a server that's gone."""

    def __init__(self, names):
        self._names = names

    def list(self):
        if isinstance(self._names, BaseException):
            raise self._names
        data = [{"id": name, "object": "model", "created": 0, "owned_by": "fake"} for name in self._names]
        return SyncPage[Model].model_validate({"object": "list", "data": data})


def use_model(monkeypatch, fake: "FakeClient") -> "FakeClient":
    """Make `fake` the client every model call uses, for this test. Returns it."""
    monkeypatch.setattr(omlx, "client", lambda: fake)
    return fake


def always(response_factory):
    """An endless reply stream, e.g. always(lambda: reply(tool_calls=[call("echo", {"text": "x"})]))."""
    while True:
        yield response_factory()


# --- what the `claude` command prints, one JSON event per line (providers/claude_cli.py reads these)

def started(tools=("WebFetch", "WebSearch"), connectors=()):
    """The command's first event: what it started with."""
    return {"type": "system", "subtype": "init", "model": "claude-sonnet-5-5", "tools": list(tools), "mcp_servers": list(connectors)}


def result(text="4", **changes):
    """The command's last event: the answer and what the call used."""
    return {
        "type": "result", "subtype": "success", "is_error": False, "result": text, "stop_reason": "end_turn",
        "uuid": "abc", "num_turns": 1, "duration_ms": 900, "duration_api_ms": 800, "total_cost_usd": 0.01,
        "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 100, "cacheCreationInputTokens": 30}},
        **changes,
    }


def asks(call_id, tool, **given):
    """Claude asking for one of its own tools."""
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": call_id, "name": tool, "input": given}]}}


def gets(call_id, content, failed=False):
    """That tool's result, as the command reports it back to Claude."""
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": failed}]}}


def printed(*events) -> str:
    return "\n".join(json.dumps(event) for event in events) + "\n"
