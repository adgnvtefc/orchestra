"""Providers: how the harness reaches a model.

    omlx.py         the local oMLX server (OpenAI-compatible): client(), send(), and for a
                    gateway in front of it: models(), accepts_key(), error_response();
                    context_window() is what the server says a model can read at once
    claude_cli.py   Claude, through the `claude` command on this Mac: send(), and for a gateway:
                    models(), error_response(). Not local, and limited to chat, web search and
                    the caller's own tools (the module says how)
    tool_server.py  how the `claude` command reaches the caller's tools: a small server, alive
                    for one call

The functions here pick the provider. send() and check() go by the model's name: one starting
with "claude:" is Claude's, everything else oMLX's. Both providers' send() return the same
plain dict. models() lists both; error_response() goes by whose error it is. accepts_key() is
oMLX's alone: a gateway asks its callers for the local server's key, whichever model they want.

To add one: a module here with send() returning that dict, and a line in each function below.
"""

from collections.abc import Callable

from orchestra.providers import claude_cli, omlx
from orchestra.providers.claude_cli import ClaudeError
from orchestra.providers.omlx import MissingAPIKey, ServerError, accepts_key

__all__ = ["ClaudeError", "MissingAPIKey", "ServerError", "accepts_key", "check", "context_window", "error_response", "models", "send"]


def send(request: dict, run_tool: Callable[[dict], str] | None = None) -> dict:
    """Send one chat request to the provider its model names; return the answer as a plain dict
    (described in omlx.send).

    `run_tool` runs one of the request's tools: Claude calls them during the call
    (claude_cli.send). The local model never does: it answers with tool_calls for the caller
    to run afterwards, and `run_tool` isn't used.
    """
    if claude_cli.handles(request["model"]):
        return claude_cli.send(request, run_tool)
    if "web" in request:
        raise ValueError('`web` is for Claude (a model named "claude:<model>"): a local model can\'t search the web by itself')
    return omlx.send(request)


def check(model: str) -> None:
    """Fail now if no call to `model` could go out at all: the local server's key isn't set
    (MissingAPIKey), or the `claude` command isn't installed (ClaudeError). For checking
    before starting something long, like a session; a call can still fail later."""
    if claude_cli.handles(model):
        claude_cli.check()
    else:
        omlx.client()


def context_window(model: str) -> int | None:
    """How many tokens `model` can be sent at once, or None if its provider can't say.
    compaction.py decides from this when a session has grown too long."""
    return claude_cli.CONTEXT_WINDOW if claude_cli.handles(model) else omlx.context_window(model)


def models() -> dict:
    """Every model a gateway can offer, in the OpenAI shape {"object": "list", "data": [...]}:
    the local server's own list, then Claude's models if the `claude` command is installed."""
    listed = omlx.models()
    return {**listed, "data": [*listed.get("data", []), *claude_cli.models()]}


def error_response(error: BaseException) -> tuple[int, dict]:
    """A failed send() as (HTTP status, error object: {"message", "type", ...}), for a gateway
    to pass on to its caller."""
    provider = claude_cli if isinstance(error, ClaudeError) else omlx
    return provider.error_response(error)
