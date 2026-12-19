"""Records: the one log of everything orchestra does for an app, one JSON object per line.

This file *is* the record format, and the only code that writes it. Every record has
the same envelope; what's left depends on its kind:

    "chat"   a model call (calls.chat): request, response, usage. The request is what was sent,
             except that an image sent inside it (a "data:" URL) is replaced by a line saying
             what it was, "[image/jpeg, 48 KB, not kept]", unless the caller asked to keep it
             (without_images): photos people upload don't belong in a log.
             The response holds `ran` only when tools ran during the call, which only Claude
             does (providers/claude_cli.py): [{"id", "tool", "ran_by", "input", "result",
             "failed"}]. ran_by "claude": one of its own (a web search), with no "tool" record,
             since orchestra didn't run it. ran_by "orchestra": one of the caller's; when an
             agent ran it, it has a "tool" record whose tool_call_id is that `id`.
    "tool"   a tool run (agent._run_tool): tool_call_id, approval (policy.Approval, or null
             if it never got that far), result. Its parent is the chat record that asked
             for it, which holds the tool's name and arguments. (With Claude the tool runs
             while that call is still going, so it is saved before its parent is.)

The envelope:

    v          format version: when the format changes, old and new records stay distinguishable
               (2 since 2026-11-22: adds `symphony`; v1 records have no such key)
    id         "<kind>_<time>_<random>", e.g. "chat_2026-10-24T01-23-51_8a6f3c": unique, and says its day
    parent     the id of the record that caused this one (a tool run, say), or null
    session    the session it belongs to, or null
    symphony   the symphony it was made for (symphony.py), or null
    app        who asked: "jewels", "chaos"; orchestra's own are "orchestra-<name>" ("orchestra-cli")
    kind       "chat" or "tool"
    time       when it started (local time)
    seconds    how long it took
    error      null, or what went wrong ("TimeoutError: ...")
    metadata   the caller's own data, stored exactly as given and never read by orchestra
    orchestra  which orchestra code ran (provenance.orchestra_version())

Everything orchestra keeps is grouped by app, one folder each (app_dir); records go in
its log, by day:

    ~/.orchestra/<app>/log/2026-10-24.jsonl
    ~/.orchestra/<app>/sessions/            (orchestrator.py)

Reading them back is here too (apps, read, find, summarize, asked, outcome, tool_call), so this stays the one module
that knows what a record's fields are.
"""

import json
import os
import re
import secrets
import threading
from collections.abc import Iterable, Iterator, Sequence
from datetime import date, datetime
from pathlib import Path

from orchestra import provenance

FORMAT_VERSION = 2
ORCHESTRA_DIR = Path.home() / ".orchestra"
# Sessions from before they were grouped by app are in ~/.orchestra/sessions/, so no app
# may be called that.
_RESERVED = {"sessions"}

# App names (and symphony names) become folder names, so they're kept to plain ones: no "/", no "..".
_PLAIN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# "<kind>_<YYYY-MM-DD>T<HH-MM-SS>_<random>": the day in it says which log file holds it.
_RECORD_ID = re.compile(r"[a-z]+_(\d{4}-\d\d-\d\d)T\d\d-\d\d-\d\d_[0-9a-f]+")
# One process (jewels' server, say) may save from several threads at once; without this,
# two long lines could interleave in the file.
_write_lock = threading.Lock()


def start(kind: str, *, app: str, metadata: dict | None = None, parent: str | None = None,  # noqa: PLR0913 (each input is a named field of the record)
          session: str | None = None, symphony: str | None = None) -> dict:
    """A new record's envelope, before the work it records starts.

    Checks the caller's input here, so a bad app name or metadata that can't be stored
    fails before any model time is spent. The caller adds its kind's fields, then fills
    in `seconds` and `error` and calls save().
    """
    check_app(app)
    if symphony is not None:
        check_name(symphony, "symphony name", "contact-a")
    metadata = {} if metadata is None else metadata
    if not isinstance(metadata, dict):
        raise ValueError(f"metadata must be a dict, not {type(metadata).__name__}")
    try:
        json.dumps(metadata)
    except (TypeError, ValueError) as error:
        raise ValueError(f"metadata must be storable as JSON: {error}") from None
    now = datetime.now()
    return {
        "v": FORMAT_VERSION,
        "id": f"{kind}_{now:%Y-%m-%dT%H-%M-%S}_{secrets.token_hex(3)}",
        "parent": parent,
        "session": session,
        "symphony": symphony,
        "app": app,
        "kind": kind,
        "time": now.isoformat(timespec="milliseconds"),
        "seconds": None,
        "error": None,
        "metadata": metadata,
        "orchestra": provenance.orchestra_version(),
    }


def check_name(name: str, what: str, example: str) -> None:
    """Raise ValueError unless `name` is plain enough to be a folder name: letters, digits, . _ -,
    not starting with . _ or - (so never "..", never hidden). `what` and `example` are for the message."""
    if not isinstance(name, str) or not _PLAIN_NAME.fullmatch(name):
        raise ValueError(f"{what} must be a plain name like {example!r} (letters, digits, . _ -), not {name!r}")


def check_app(app: str) -> None:
    """Raise ValueError unless `app` can be an app name: it becomes a folder name."""
    check_name(app, "app", "jewels")
    if app in _RESERVED:
        raise ValueError(f"app can't be called {app!r}: ~/.orchestra/{app}/ holds sessions from before apps")


def app_dir(app: str) -> Path:
    """The folder everything of `app`'s lives in: ~/.orchestra/<app>/."""
    check_app(app)
    return ORCHESTRA_DIR / app


def save(record: dict) -> Path:
    """Append `record` to its app's log for the day it started. Returns the file."""
    path = app_dir(record["app"]) / "log" / f"{record['time'][:10]}.jsonl"
    # default=str: the model's time is already spent, so anything JSON can't encode is
    # written as its str() rather than losing the record
    data = (json.dumps(record, default=str) + "\n").encode()
    with _write_lock:  # threads in this process
        path.parent.mkdir(parents=True, exist_ok=True)
        # One write() of the whole line to a file opened for appending: another *process*
        # appending to the same file (the gateway and an app both writing one app's log)
        # can't land in the middle of it, as it could between a buffered file's several
        # writes. New log files are owner-only: they hold every prompt and answer.
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            written = os.write(fd, data)
            while written < len(data):  # a regular file takes it all at once; this is only in case
                written += os.write(fd, data[written:])
        finally:
            os.close(fd)
    return path


def apps() -> list[str]:
    """Every app that has records, sorted: the folders in ~/.orchestra/ with a log/ in them."""
    if not ORCHESTRA_DIR.is_dir():
        return []
    return sorted(folder.name for folder in ORCHESTRA_DIR.iterdir() if (folder / "log").is_dir())


def read(app: str, day: str | None = None) -> Iterator[dict]:
    """Every record of `app`, oldest first, or only those of one `day` ("2026-12-14": only that
    day's file is opened). A line that isn't a record raises ValueError saying where, rather
    than being skipped: a log viewer shouldn't hide damage."""
    for path in sorted((app_dir(app) / "log").glob(f"{day or '*'}.jsonl")):
        yield from _read_file(path)


def last_time(app: str) -> str | None:
    """When `app`'s newest record started, or None if it has none. Only the end of its newest
    log file is read (the last line: records are appended as they finish), so this stays
    quick however much is logged."""
    for path in sorted((app_dir(app) / "log").glob("*.jsonl"), reverse=True):
        with path.open("rb") as file:
            end = file.seek(0, os.SEEK_END)
            tail = b""
            while end and b"\n" not in tail.rstrip(b"\n"):  # until the tail holds a whole last line
                start = max(0, end - 65536)
                file.seek(start)
                tail = file.read(end - start) + tail
                end = start
        lines = tail.splitlines()
        if lines:
            try:
                return json.loads(lines[-1])["time"]
            except ValueError:
                raise ValueError(f"{path}: its last line isn't a record") from None
    return None


def milliseconds(time: str) -> int:
    """A record's time as milliseconds since 1970, which means the same moment anywhere. (A
    record's own time is this Mac's clock with no zone: fine here, wrong on a phone abroad.)"""
    return int(datetime.fromisoformat(time).timestamp() * 1000)


def find(record_id: str) -> dict | None:
    """The record with this id, from any app, or None. Only the logs for the day the id
    names are read."""
    match = _RECORD_ID.fullmatch(record_id)
    if not match:
        return None
    for app in apps():
        path = app_dir(app) / "log" / f"{match[1]}.jsonl"
        if path.is_file():
            for record in _read_file(path):
                if record["id"] == record_id:
                    return record
    return None


def summarize(records: Iterable[dict]) -> dict:
    """Totals over some records:

        chats, tools          how many of each kind
        errors                calls and runs that failed
        cut_off               model calls that ran out of max_tokens (finish_reason "length")
        tokens                {"prompt", "completion", "cached"}, over the model calls
        seconds               time spent, over all of them
        first, last           the earliest and latest start time, or None if there were none
    """
    totals = {"chats": 0, "tools": 0, "errors": 0, "cut_off": 0,
              "tokens": {"prompt": 0, "completion": 0, "cached": 0}, "seconds": 0.0, "first": None, "last": None}
    for record in records:
        totals["chats" if record["kind"] == "chat" else "tools"] += 1
        totals["errors"] += record["error"] is not None
        totals["seconds"] += record["seconds"] or 0
        totals["first"] = min(totals["first"] or record["time"], record["time"])
        totals["last"] = max(totals["last"] or record["time"], record["time"])
        if record["kind"] == "chat":
            totals["cut_off"] += (record.get("response") or {}).get("finish_reason") == "length"
            for key in totals["tokens"]:
                totals["tokens"][key] += (record.get("usage") or {}).get(key, 0)
    totals["seconds"] = round(totals["seconds"], 3)
    return totals


def day_summary(day: str | None = None) -> dict:
    """One day's model calls over every app (today's, unless `day` says another). Numbers and
    times only: nothing a call sent or got back.

        day       the day counted, "2026-12-14", by this Mac's clock
        calls     model calls that day
        errors    how many of them failed
        cut_off   how many ran out of max_tokens
        tokens    {"prompt", "completion", "cached"}
        seconds   the time they took
        apps      [{"name", "calls", "last"}], one per app with a model call that day, latest first
        latest    {"app", "ts"}: the newest record of all, that day or not (None if there are none)

    `last` and `ts` are milliseconds since 1970 (see milliseconds()).
    """
    day = day or date.today().isoformat()
    per_app = {app: summarize(record for record in read(app, day) if record["kind"] == "chat") for app in apps()}
    busy = sorted(((app, totals) for app, totals in per_app.items() if totals["chats"]), key=lambda pair: pair[1]["last"], reverse=True)
    newest = max(((time, app) for app in per_app if (time := last_time(app))), default=None)
    return {
        "day": day,
        "calls": sum(totals["chats"] for _, totals in busy),
        "errors": sum(totals["errors"] for _, totals in busy),
        "cut_off": sum(totals["cut_off"] for _, totals in busy),
        "tokens": {key: sum(totals["tokens"][key] for _, totals in busy) for key in ("prompt", "completion", "cached")},
        "seconds": round(sum(totals["seconds"] for _, totals in busy), 3),
        "apps": [{"name": app, "calls": totals["chats"], "last": milliseconds(totals["last"])} for app, totals in busy],
        "latest": {"app": newest[1], "ts": milliseconds(newest[0])} if newest else None,
    }


def without_images(messages: Sequence[dict], note: str = "not kept") -> list[dict]:
    """`messages` with every image that's inside them replaced by a line saying what it was:
    "[image/jpeg, 48 KB, not kept]". Nothing given is changed: a message with an image is copied.

    Only an image sent as data (an image_url part whose URL starts "data:") is replaced; a
    link to an image somewhere is a reference, not the image, and stays. `note`: the line's
    last words ("not shown", for showing a record whose images were kept).
    """
    cleaned = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(_inline_image(part) for part in content):
            content = [{**part, "image_url": {**part["image_url"], "url": _image_line(part["image_url"]["url"], note)}}
                       if _inline_image(part) else part for part in content]
            message = {**message, "content": content}
        cleaned.append(message)
    return cleaned


def _inline_image(part: object) -> bool:
    """Whether a content part is an image sent as data: {"type": "image_url", "image_url": {"url": "data:..."}}."""
    url = part.get("image_url", {}).get("url") if isinstance(part, dict) and isinstance(part.get("image_url"), dict) else None
    return isinstance(url, str) and url.startswith("data:")


def _image_line(url: str, note: str) -> str:
    """"data:image/jpeg;base64,/9j/4AAQ..." -> "[image/jpeg, 48 KB, not kept]": its type and size, not its data."""
    header, _, data = url[len("data:"):].partition(",")
    kind = header.split(";")[0] or "data"
    size = len(data) * 3 // 4 if header.endswith(";base64") else len(data)  # base64 writes 3 bytes as 4 characters
    return f"[{kind}, {max(1, round(size / 1024)):,} KB, {note}]"


def asked(record: dict) -> str:
    """What a chat record's call asked: the text of the last user message it sent ("" if none)."""
    for message in reversed(record["request"]["messages"]):
        if message.get("role") == "user":
            content = message.get("content") or ""
            if isinstance(content, str):
                return content
            # the other OpenAI form: a list of parts, the text ones {"type": "text", "text": ...}
            return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def outcome(record: dict) -> str:
    """How a record's work ended, in one word: "error", "cut off" (a model call that ran out
    of max_tokens), or "ok"."""
    if record["error"] is not None:
        return "error"
    if record["kind"] == "chat" and (record.get("response") or {}).get("finish_reason") == "length":
        return "cut off"
    return "ok"


def tool_call(record: dict, parent: dict | None) -> dict | None:
    """The call a tool record ran, as the model wrote it: {"name", "arguments"} (arguments is a
    JSON string). A tool record doesn't hold it: its `parent`, the chat record that asked for the
    run, does, among its response's tool_calls (the local model) or in its `ran` (Claude). None if
    `parent` isn't given or doesn't hold this call."""
    response = (parent or {}).get("response") or {}
    for call in response.get("tool_calls") or []:
        if call.get("id") == record.get("tool_call_id"):
            return {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}
    for ran in response.get("ran") or []:  # Claude called it during the model call: it's listed there instead
        if ran.get("id") == record.get("tool_call_id"):
            return {"name": ran["tool"], "arguments": json.dumps(ran["input"])}
    return None


def _read_file(path: Path) -> Iterator[dict]:
    with path.open() as file:
        for number, line in enumerate(file, 1):
            try:
                yield json.loads(line)
            except ValueError:
                raise ValueError(f"{path}:{number}: not a record") from None
