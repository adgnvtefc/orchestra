"""oMLX: a local MLX model server that speaks the OpenAI chat-completions API.

Everything that knows how to talk to the model server lives here: the client (URL,
API key, timeout), sending one request, and reading the response (including oMLX's
extra `reasoning_content`). The rest of orchestra never sees a client or the openai
SDK's types: it calls send() and gets plain dicts back. Recording the call is calls.chat()'s job.

(A second provider, e.g. Anthropic's native API, would be a module here with the same
functions returning the same dict.)
"""

import functools
import os

from openai import OpenAI

# How long one attempt may take. Local models can be slow (model load + long prefill +
# thinking); the slowest recorded call so far took 83 s.
TIMEOUT = 600
# The openai SDK retries failed attempts by itself: connection errors, timeouts, and
# 408/409/429/5xx responses, waiting 0.5 s to 8 s in between. 2 is the SDK's default,
# written out so it's a decision here rather than a hidden one. Since timeouts are retried
# too, a call that keeps timing out takes up to (1 + MAX_RETRIES) * TIMEOUT before failing.
MAX_RETRIES = 2


class MissingAPIKey(Exception):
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
        raw (the server's whole response as JSON, exactly as it was sent: for passing on unchanged)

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
    }
