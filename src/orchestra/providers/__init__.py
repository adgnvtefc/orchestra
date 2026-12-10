"""Providers: how the harness reaches a model.

    omlx.py         the local oMLX server (OpenAI-compatible): client(), send(), and for a
                    gateway in front of it: models(), accepts_key(), error_response()
    claude_cli.py   Claude, through the `claude` command on this Mac: send(). Not local, and
                    limited to chat and web search (the module says how)

send() here picks the provider from the request's model: one starting with "claude:" goes to
Claude, everything else to oMLX. Both return the same plain dict.

To add one: a module here with send() returning that dict, and a line in send() below.
"""

from orchestra.providers import claude_cli, omlx
from orchestra.providers.claude_cli import ClaudeError
from orchestra.providers.omlx import MissingAPIKey, ServerError, accepts_key, error_response, models

__all__ = ["ClaudeError", "MissingAPIKey", "ServerError", "accepts_key", "check", "error_response", "models", "send"]


def send(request: dict) -> dict:
    """Send one chat request to the provider its model names; return the answer as a plain dict
    (described in omlx.send)."""
    provider = claude_cli if claude_cli.handles(request["model"]) else omlx
    return provider.send(request)


def check(model: str) -> None:
    """Fail now if no call to `model` could go out at all: the local server's key isn't set
    (MissingAPIKey), or the `claude` command isn't installed (ClaudeError). For checking
    before starting something long, like a session; a call can still fail later."""
    if claude_cli.handles(model):
        claude_cli.check()
    else:
        omlx.client()
