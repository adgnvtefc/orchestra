"""Model calls for any app: each one is made and recorded in the same function.

    from orchestra import chat
    reply = chat(app="jewels", model="Qwen3.8-27B-MLX-8bit", messages=[...], metadata={"job": job_id})
    reply.content, reply.id

Recording lives inside the call, not next to it, so no call can happen unrecorded. The
record (format in records.py) holds the full request, so each one is a complete example
on its own: exactly what the model was sent, and everything it sent back.

Two exceptions. Images sent inside a request (a photo someone uploaded, say) reach the model
but aren't kept in the record: a line saying what each was takes its place. That's the
default, so a private photo never depends on a call remembering to ask; chat(...,
keep_images=True) keeps them (requirement R30). And chat(..., ephemeral=True) leaves no
record at all (requirement R5): asked for, never assumed. Its reply's id is None.

This module knows nothing about the model server: talking to it, and what its responses
look like, is the provider's (providers/omlx.py).
"""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from orchestra import records
from orchestra.providers import send


@dataclass(frozen=True)
class Reply:
    """What a chat call returns: the model's answer, plus the id of its record."""

    id: str | None  # the record's id: how the caller refers to this call later. None if ephemeral (no record)
    content: str | None
    reasoning: str | None  # the model's thinking, when the server splits it out of the content
    tool_calls: list[dict]  # [{"id", "type", "function": {"name", "arguments"}}], or []
    finish_reason: str | None  # "stop", "tool_calls", or "length" (cut off by max_tokens)
    model: str | None  # the model the server says answered
    usage: dict  # {"prompt", "completion", "cached"} tokens
    seconds: float
    # The server's whole response as JSON, exactly as sent (oMLX's extra fields included).
    # For passing on unchanged, as the gateway does. Not recorded: the record already has its content.
    raw: dict
    # Tools that ran during the call, in order: Claude's own (web searches) and the caller's that
    # Claude called through run_tool. [{"id", "tool", "ran_by", "input", "result", "failed"}].
    # Not tool_calls: those are still for the caller to run. Empty for the local model.
    ran: list[dict] = field(default_factory=list)

    @property
    def message(self) -> dict:
        """The reply as an assistant message, ready to append to the conversation for the next call.

        Reasoning is left out: a smaller context, and earlier messages stay byte-identical,
        which keeps the server's prompt cache hitting. (It's kept in the record.)
        """
        message = {"role": "assistant"}
        if self.content is not None:
            message["content"] = self.content
        if self.tool_calls:  # their ids are what the tool results point back to
            message["tool_calls"] = self.tool_calls
        return message

    @property
    def messages(self) -> list[dict]:
        """Everything this reply adds to the conversation, ready to append for the next call.

        For the local model that's `message` alone. For Claude, tools ran during the call (`ran`),
        so they come first, written the way a local model's would be: one assistant message that
        asks for them all, a tool message with each result, then the answer. With them in the
        conversation, the next call shows Claude what it read, not only what it said.
        """
        if not self.ran:
            return [self.message]
        asked = [{"id": ran["id"], "type": "function", "function": {"name": ran["tool"], "arguments": json.dumps(ran["input"])}}
                 for ran in self.ran]
        results = [{"role": "tool", "tool_call_id": ran["id"], "content": ran["result"] or ""} for ran in self.ran]
        return [{"role": "assistant", "content": None, "tool_calls": asked}, *results, self.message]


def chat(*, app: str, model: str, messages: Sequence[dict], temperature: float | None = None,  # noqa: PLR0913 (the public call: each input is a named option)
         max_tokens: int | None = None, tools: list[dict] | None = None, metadata: dict | None = None,
         parent: str | None = None, session: str | None = None, symphony: str | None = None,
         ephemeral: bool = False, keep_images: bool = False,
         run_tool: Callable[[dict, str | None], str] | None = None, web: bool | None = None) -> Reply:
    """Send `messages` to `model`, record the call under `app`, and return the reply.

    `metadata` is yours: any JSON-storable dict, kept with the record and never read here.
    `parent`/`session` link the record to whatever caused it, and `symphony` names the symphony
    it was made for (records.py).

    A failed call is recorded too, with its error, and then raised.

    An image inside `messages` (an image_url part holding the image itself, as a "data:" URL)
    is sent to the model as given, but the record keeps only a line saying what it was:
    "[image/jpeg, 48 KB, not kept]". `keep_images=True` records it whole.

    `ephemeral=True`: nothing is recorded, not even a failure; everything else is the same
    (the app and metadata are still checked, so a mistake fails the same way either way).

    Two options are for Claude (a model named "claude:<model>": providers/claude_cli.py):

    `run_tool` lets Claude use `tools` during the call. The local model answers with
    reply.tool_calls and the caller runs them afterwards; Claude can't hand a call back, so it
    calls run_tool(call, parent) each time it wants one and waits for the result as text. `call`
    has the shape of one of reply.tool_calls; `parent` is this call's record id (None if
    ephemeral), for the caller to link whatever it records. What ran is in reply.ran. With a
    local model, run_tool isn't used.

    `web`: whether Claude may also search the web and open pages by itself. Left out, it may
    when it's given no tools and may not when it is. A local model can't: `web` is refused.
    """
    record = records.start("chat", app=app, metadata=metadata, parent=parent, session=session, symphony=symphony)
    # Exactly what's sent. Unset options are left out, so the server's defaults apply.
    request = {"model": model, "messages": list(messages)}
    if temperature is not None:
        request["temperature"] = temperature
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    if tools:  # some servers reject an empty tools list
        request["tools"] = tools
    if web is not None:
        request["web"] = web
    # Recorded as sent, but for images inside it (records.without_images), unless they're to be kept.
    record["request"] = request if keep_images else {**request, "messages": records.without_images(request["messages"])}

    started = time.monotonic()
    try:
        answer = send(request, (lambda call: run_tool(call, None if ephemeral else record["id"])) if run_tool else None)
    except BaseException as error:  # Ctrl-C included: an interrupted call is still a call
        record["seconds"] = _since(started)
        record["error"] = f"{type(error).__name__}: {error}"
        if not ephemeral:
            records.save(record)
        raise

    reply = Reply(
        id=None if ephemeral else record["id"],
        content=answer["content"],
        reasoning=answer["reasoning"],
        tool_calls=answer["tool_calls"],
        finish_reason=answer["finish_reason"],
        model=answer["model"],
        usage=answer["usage"],
        seconds=_since(started),
        raw=answer["raw"],
        ran=answer["ran"],
    )
    record["seconds"] = reply.seconds
    record["response"] = {
        "content": reply.content,
        "reasoning": reply.reasoning,
        "tool_calls": reply.tool_calls,
        "finish_reason": reply.finish_reason,
        "model": reply.model,
    }
    if reply.ran:  # only when there is something: a local call's record is as it always was
        record["response"]["ran"] = reply.ran
    record["usage"] = {**reply.usage, "server": answer["server_usage"]}
    if not ephemeral:
        records.save(record)
    return reply


def _since(started: float) -> float:
    return round(time.monotonic() - started, 3)
