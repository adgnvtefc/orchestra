"""oMLX: a local MLX model server that speaks the OpenAI chat-completions API.

Everything that knows how to talk to the model server lives here: the client (URL,
API key, timeout), sending one request, and reading the response (including oMLX's
extra `reasoning_content`). The rest of orchestra never sees a client or the openai
SDK's types: it calls send() and gets plain dicts back. Recording the call is calls.chat()'s job.

(A second provider, e.g. Anthropic's native API, would be a module here with the same
functions returning the same dict.)
"""

import functools
import hmac
import os

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

# How long one attempt may take. Local models can be slow (model load + long prefill +
# thinking); the slowest recorded call so far took 83 s.
TIMEOUT = 600
# The openai SDK retries failed attempts by itself: connection errors, timeouts, and
# 408/409/429/5xx responses, waiting 0.5 s to 8 s in between. 2 is the SDK's default,
# written out so it's a decision here rather than a hidden one. Since timeouts are retried
# too, a call that keeps timing out takes up to (1 + MAX_RETRIES) * TIMEOUT before failing.
MAX_RETRIES = 2


class ServerError(Exception):
    """The server answered, but with an error instead of a reply. oMLX does this when a call
    fails after it already sent its 200 headers (its keepalive mode): the body is only
    {"error": {...}}. Seen when a model runs out of max_tokens in the middle of a tool call
    (code "incomplete_tool_call"). `error` is the server's error object, as it sent it."""

    def __init__(self, error: dict):
        self.error = error
        super().__init__(f"{error.get('message')} ({error.get('code')})")


class MissingAPIKey(Exception):  # noqa: N818 (the guide for apps names it; an app may catch it)
    """The model server's API key isn't set. An ordinary exception, so a program using the
    harness can catch it; only an interface (the CLI) decides to exit over it."""


def make_client() -> OpenAI:
    """Return an OpenAI client pointed at oMLX, from OMLX_BASE_URL and OMLX_API_KEY.

    Only *reads* environment variables. Loading a .env file into them is the interface's
    job (the CLI does it): a library shouldn't change its host program's environment.
    """
    # get the api key
    api_key = os.environ.get("OMLX_API_KEY")
    if not api_key:
        raise MissingAPIKey("OMLX_API_KEY is not set: put it in .env (see .env.example) or in the environment")
    return OpenAI(
        base_url=os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000/v1"),
        api_key=api_key,
        timeout=TIMEOUT,
        max_retries=MAX_RETRIES,
    )


@functools.cache  # made on first use, then the same client every time: calls share its connections
def client() -> OpenAI:
    """oMLX's client, the one every oMLX call uses. Made from the environment on first use.

    Raises MissingAPIKey if the key isn't set (and caches nothing, so setting it later
    works), which makes calling this the way to check, before doing anything else, that
    calls will be able to go out. Tests replace it with a scripted fake.
    """
    return make_client()


def send(request: dict) -> dict:
    """Send one chat request; return the answer as a plain dict:

        content, reasoning, tool_calls ([{"id", "type", "function": {"name", "arguments"}}], or []),
        finish_reason, model (what the server says answered),
        usage ({"prompt", "completion", "cached"} tokens), server_usage (the server's own block),
        raw (the server's whole response as JSON, exactly as it was sent: for passing on unchanged),
        ran (tools the provider ran by itself during the call: always [] here, since oMLX only
             asks for tools and orchestra runs them; see claude_cli.py)

    `request` is sent exactly as given: {"model", "messages", and any of "temperature",
    "max_tokens", "tools"}.
    """
    # This becomes: POST {base_url}/chat/completions with a JSON body like
    #   {
    #     "model": "Qwen3.8-27B-MLX-8bit",       which model on the server (one server can host many)
    #     "messages": [                           the ENTIRE conversation so far; the model is stateless
    #       {"role": "system", "content": "..."},
    #       {"role": "user", "content": "..."},
    #       {"role": "assistant", "content": None, "tool_calls": [...]},
    #       {"role": "tool", "tool_call_id": "call_1", "content": "..."},
    #     ],
    #     "tools": [                              menu of functions the model MAY ask us to run
    #       {"type": "function", "function": {"name": ..., "description": ..., "parameters": <JSON Schema>}},
    #     ],
    #     "temperature": 0.6                      randomness; lower = more consistent tool calls
    #   }
    response = client().chat.completions.create(**request)

    # The response JSON looks like
    #   {
    #     "id": "...", "model": "...",
    #     "choices": [                            list because you can request n>1 samples; we use 1
    #       {
    #         "index": 0,
    #         "finish_reason": "stop" | "tool_calls" | "length",   why the model stopped generating
    #         "message": {
    #           "role": "assistant",
    #           "content": "text answer" or None,
    #           "reasoning_content": "...",       oMLX/Qwen's thinking, split out of the content
    #           "tool_calls": [                   present only when the model wants tools run
    #             {"id": "call_1", "type": "function",
    #              "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}},   arguments is a JSON STRING
    #           ],
    #         },
    #       }
    #     ],
    #     "usage": {"prompt_tokens": ..., "completion_tokens": ..., "prompt_tokens_details": {"cached_tokens": ...}},
    #   }
    # The SDK parses this into Python objects, so fields are attributes: response.choices[0].message.content
    if not response.choices:  # a 200 whose body is only {"error": {...}}: see ServerError
        error = (response.model_extra or {}).get("error")
        raise ServerError(error if isinstance(error, dict) else {"message": "the server's reply had no choices", "code": None})
    choice = response.choices[0]
    message = choice.message
    usage = {"prompt": 0, "completion": 0, "cached": 0}
    if response.usage:
        details = response.usage.prompt_tokens_details
        usage = {
            "prompt": response.usage.prompt_tokens or 0,
            "completion": response.usage.completion_tokens or 0,
            "cached": (details.cached_tokens or 0) if details else 0,
        }
    return {
        "content": message.content,
        "reasoning": getattr(message, "reasoning_content", None),
        "tool_calls": [call.model_dump() for call in message.tool_calls or []],
        "finish_reason": choice.finish_reason,
        "model": response.model,
        "usage": usage,
        # oMLX's own usage block adds timings (tokens per second, time to first token)
        "server_usage": response.usage.model_dump() if response.usage else None,
        # exclude_unset: only the fields the server actually sent (checked against oMLX's wire
        # JSON: identical), not the SDK's defaults for fields it didn't
        "raw": response.model_dump(exclude_unset=True),
        "ran": [],
    }


def models() -> dict:
    """The server's list of models, as JSON exactly as it sent it: {"object": "list", "data": [...]}.
    (exclude_unset checked against oMLX's wire JSON: identical.)"""
    return client().models.list().model_dump(exclude_unset=True)


_windows: dict[str, int] = {}  # model -> its context window, once the server has said it (it doesn't change)


def context_window(model: str) -> int | None:
    """How many tokens `model` can be sent at once, as the server's model list says
    (`max_model_len`, oMLX's own field). None if the server doesn't list the model or doesn't say."""
    if model not in _windows:
        said = next((entry.get("max_model_len") for entry in models().get("data", []) if entry.get("id") == model), None)
        if not isinstance(said, int) or said <= 0:
            return None
        _windows[model] = said
    return _windows[model]


def accepts_key(key: str) -> bool:
    """Whether `key` is the model server's own API key.

    For a gateway in front of the server: it asks callers for exactly what the server
    would, so it never lets in anyone the server wouldn't. Compared in constant time
    (hmac.compare_digest), so how long the check takes says nothing about the key.
    Raises MissingAPIKey if the server's key isn't set.
    """
    return hmac.compare_digest(key.encode(), client().api_key.encode())


def error_response(error: BaseException) -> tuple[int, dict]:
    """A failed send() as (HTTP status, error object: {"message", "type", ...}), for passing on
    to a caller. (Wrapping it in a response body is the caller's job.)

    The server's own refusals (400, 401, 404, 500...) keep their status and the server's
    error object; a timeout is 504 and an unreachable server 502, the usual statuses for a
    gateway whose upstream failed; anything else is 500.
    """
    if isinstance(error, ServerError):  # the server's own error object, though it came with a 200
        return 500, error.error
    if isinstance(error, APIStatusError):
        if isinstance(error.body, dict):
            return error.status_code, error.body
        return error.status_code, {"message": str(error), "type": "server_error"}
    if isinstance(error, APITimeoutError):  # before APIConnectionError: it's a subclass
        return 504, {"message": "the model server timed out", "type": "timeout"}
    if isinstance(error, APIConnectionError):
        return 502, {"message": "the model server can't be reached", "type": "connection_error"}
    return 500, {"message": f"{type(error).__name__}: {error}", "type": "server_error"}
