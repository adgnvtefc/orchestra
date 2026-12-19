"""Compaction: a long session is sent to the model in a shorter form. Nothing is deleted.

The rule is the same for every session, whatever its agent or app:

    When    Right after a model call that used more than half of its model's context window
            (prompt plus completion tokens, as the model server counted them; the window is
            the one the provider reports for that model).

    What    From then on the model is sent, in this order:
              1. the system prompt
              2. the session's oldest 3 messages
              3. one summary of everything between
              4. the newest 3 messages, and whatever is added after them
            The summary is written by one model call, recorded like any other. At the next
            compaction the old summary and the messages after it become a new summary; the
            oldest 3 stay the session's first 3.

    Whole   A tool call is never separated from its results (the model server rejects a
            result without its call), so "3" can be 4 or more at an edge.

    Still   If what's left is still over the limit (measured roughly, by its length), it is
    too     cut by position, oldest first: the oldest 3 one at a time, then the summary, then
    long    the older of the newest messages. The system prompt and the newest message are
            never cut.

The session's own file, messages.jsonl, keeps every message as it was: only what the model
is sent changes. What is sent in its place is in the session's folder, in compaction.json:

    {"head": [1, 4],        which of the oldest messages are still sent: messages[1:4]
     "summary": "...",      the summary's text, or null once it was cut
     "upto": 57,            messages before this one (and after the head) are the ones summarized
     "folded": 53,          how many messages the summary stands for
     "times": 2, "at": "2026-12-18T21:04:10"}

This module owns that file and the rule. The agent loop asks view() what to send, and calls
after_call() once each model call's messages are in the session.
"""

import json
import os
from datetime import datetime

from orchestra import providers
from orchestra.calls import chat
from orchestra.session import Session

KEEP_OLDEST, KEEP_NEWEST = 3, 3
FRACTION = 0.5  # of the model's context window: past this, compact
CHARS_PER_TOKEN = 3  # for the rough "is it still too long" check only; English runs nearer 4, so this errs towards cutting
SUMMARY_TOKENS = 6000  # a cap on the summary call, thinking included
STATE_FILE = "compaction.json"

SUMMARIZE = (
    "You are compacting a long conversation so that it can go on in less space. Below is the part "
    "that the assistant will no longer be shown. Write what will be shown in its place: everything "
    "the assistant needs in order to carry on as if it had read it all. Keep facts and preferences "
    "the user stated, names, numbers, dates, decisions, promises made, what was done and found "
    "(including by tools), and anything still open. Plain sentences or short bullets. No preamble, "
    "no comments about summarizing, and nothing that isn't in the text."
)


def view(session: Session) -> list[dict]:
    """The messages to send the model for this session: all of them, until it has been
    compacted; after that, the shorter form described at the top."""
    messages, state = session.messages, load(session)
    if state is None:
        return list(messages)
    start, end = state["head"]
    summary = [_summary_message(state)] if state["summary"] else []
    return [messages[0], *messages[start:end], *summary, *messages[state["upto"]:]]


def after_call(session: Session, model: str, used: int) -> dict | None:
    """Compact the session if the model call that just finished used more than the limit.
    `used`: that call's prompt plus completion tokens. Returns what happened, for the trace:
    None (nothing to do), or {"used", "limit", "folded", "record"} with the summary call's
    record id, or {"used", "limit", "failed": why}."""
    window = providers.context_window(model)
    if not window or used <= window * FRACTION:
        return None
    limit = int(window * FRACTION)
    messages = session.messages
    state = load(session) or {"head": [1, _unit_end(messages, 1, KEEP_OLDEST)], "summary": None, "folded": 0, "times": 0}
    state.setdefault("upto", state["head"][1])
    upto = _newest_start(messages)
    if upto <= state["upto"]:  # nothing lies between what's kept and the newest messages
        return None

    reply = chat(app=session.app, model=model, max_tokens=SUMMARY_TOKENS, session=session.id, symphony=session.symphony,
                 ephemeral=session.ephemeral, metadata={"compaction": True},
                 messages=[{"role": "system", "content": SUMMARIZE},
                           {"role": "user", "content": _transcript(state["summary"], messages[state["upto"]:upto])}])
    summary = (reply.content or "").strip()
    if reply.finish_reason == "length" or not summary:  # cut off, so possibly unfinished thinking: not a summary
        return {"used": used, "limit": limit, "failed": "the summary was cut off or empty", "record": reply.id}

    folded = state["folded"] + upto - state["upto"]
    state = {"head": state["head"], "summary": summary, "upto": upto, "folded": folded,
             "times": state["times"] + 1, "at": datetime.now().isoformat(timespec="seconds")}
    state = _fit(messages, state, limit)
    save(session, state)
    return {"used": used, "limit": limit, "folded": folded, "record": reply.id}


def load(session: Session) -> dict | None:
    """The session's compaction.json, or None if it was never compacted."""
    path = session.dir / STATE_FILE
    return json.loads(path.read_text()) if path.exists() else None


def save(session: Session, state: dict) -> None:
    path = session.dir / STATE_FILE
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    os.replace(tmp, path)  # atomic: a crash leaves the old state or the new one, never half of one


def _summary_message(state: dict) -> dict:
    return {"role": "user", "content": f"[A summary, written by orchestra, of {state['folded']} earlier messages "
                                       f"that are no longer shown here:]\n{state['summary']}"}


def _unit_end(messages: tuple[dict, ...], start: int, count: int = 1) -> int:
    """The index just past `count` messages starting at `start`, moved on past any tool
    results, so a tool call stays with them."""
    end = min(start + count, len(messages))
    while end < len(messages) and messages[end]["role"] == "tool":
        end += 1
    return end


def _newest_start(messages: tuple[dict, ...]) -> int:
    """Where the newest KEEP_NEWEST messages begin, moved back so a tool result keeps its call."""
    start = max(len(messages) - KEEP_NEWEST, 1)
    while start > 1 and messages[start]["role"] == "tool":
        start -= 1
    return start


def _fit(messages: tuple[dict, ...], state: dict, limit: int) -> dict:
    """Cut by position, oldest first, until what would be sent is under `limit` tokens (roughly:
    by length) or only the system prompt and the newest message are left."""
    while _tokens([messages[0], *messages[state["head"][0]:state["head"][1]],
                   *([_summary_message(state)] if state["summary"] else []), *messages[state["upto"]:]]) > limit:
        start, end = state["head"]
        if start < end:
            state = {**state, "head": [min(_unit_end(messages, start), end), end]}
        elif state["summary"]:
            state = {**state, "summary": None}
        elif _unit_end(messages, state["upto"]) < len(messages):  # always leave the newest message (with its call, if it's a tool result)
            state = {**state, "upto": _unit_end(messages, state["upto"])}
        else:
            break
    return state


def _tokens(messages: list[dict]) -> int:
    return sum(len(json.dumps(message, ensure_ascii=False, default=str)) for message in messages) // CHARS_PER_TOKEN


def _transcript(earlier: str | None, messages: tuple[dict, ...]) -> str:
    """The part being summarized, as text for the summary call: the summary so far (if any),
    then each message with who said it. Tool calls and their results are written out."""
    lines = [f"[The summary so far, of what came before this part:]\n{earlier}\n"] if earlier else []
    for message in messages:
        if message["role"] == "tool":
            lines.append(f"[tool result]\n{message.get('content') or ''}")
            continue
        if message.get("content"):
            lines.append(f"[{message['role']}]\n{message['content']}")
        for call in message.get("tool_calls") or []:
            lines.append(f"[{message['role']} used the tool {call['function']['name']}]\n{call['function']['arguments']}")
    return "\n\n".join(lines)
