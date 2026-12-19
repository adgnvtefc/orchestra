"""Pages: the HTML the UI shows (ui.py serves it). Each function takes data that's already
been read and returns one whole page as text. Nothing here reads a file or speaks HTTP.
What a record's fields mean is records.py's (its docstring is the format; outcome() and
tool_call() are its readers).

Every piece of text that comes from a record, a file or a URL goes through e() (html.escape)
before it's put in a page, so a prompt that contains "<script>" is shown, never run. There's
no JavaScript at all: every click is a plain link, and anything that opens is a <details>.
"""

import json
from html import escape as e
from urllib.parse import quote

from orchestra import records
from orchestra.interfaces.wording import count, duration, tokens

MAX_ASKED = 160  # a call's row shows this much of what was asked; the whole of it is on the call's own page
MAX_RESULT = 1200  # a tool result longer than this is folded shut in a session's page
MAX_FILE = 200_000  # a content file's page shows this many characters of it

STYLE = """
:root { --bg:#faf9f5; --panel:#fff; --line:#e4e2da; --text:#1f1e1c; --soft:#6b6a65; --tint:#f0eee6;
        --warn:#8a5a00; --warn-bg:#faeeda; --bad:#a32d2d; --bad-bg:#fcebeb; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#1c1b19; --panel:#252422; --line:#3a3936; --text:#eceae3; --soft:#a3a199; --tint:#302f2c;
          --warn:#fac775; --warn-bg:#412402; --bad:#f09595; --bad-bg:#501313; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 -apple-system, system-ui, sans-serif; }
a { color:inherit; text-decoration:none; }
a:hover { text-decoration:underline; }
header { display:flex; gap:10px; align-items:center; padding:10px 16px; border-bottom:1px solid var(--line); }
header b { font-weight:600; }
.layout { display:flex; min-height:calc(100vh - 43px); }
nav.apps { width:190px; flex:none; border-right:1px solid var(--line); padding:8px 0; }
nav.apps a { display:block; padding:5px 16px; color:var(--soft); }
nav.apps a.here { background:var(--tint); color:var(--text); }
main { flex:1; min-width:0; padding:16px 20px 40px; }
h1 { font-size:18px; font-weight:600; margin:0 0 12px; }
.tabs { display:flex; gap:18px; border-bottom:1px solid var(--line); margin:0 0 14px; }
.tabs a { padding:0 0 6px; color:var(--soft); }
.tabs a.here { color:var(--text); font-weight:600; border-bottom:2px solid var(--text); }
.metrics { display:grid; grid-template-columns:repeat(auto-fit, minmax(120px, 1fr)); gap:10px; margin:0 0 16px; }
.metric { background:var(--tint); border-radius:8px; padding:8px 12px; }
.metric span { display:block; font-size:12px; color:var(--soft); }
.metric b { font-size:20px; font-weight:600; }
table { width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--line); border-radius:8px; }
th { text-align:left; font-weight:400; color:var(--soft); font-size:12px; }
th, td { padding:6px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
tr:last-child td { border-bottom:none; }
td.num, th.num { text-align:right; white-space:nowrap; }
td.when { white-space:nowrap; color:var(--soft); }
td.name { white-space:nowrap; }
td.asked { max-width:0; width:60%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.mono, td.num, td.when { font-family:ui-monospace, Menlo, monospace; font-size:12px; }
.pill { font-size:11px; padding:1px 7px; border-radius:8px; background:var(--tint); color:var(--soft); white-space:nowrap; }
.pill.warn { background:var(--warn-bg); color:var(--warn); }
.pill.bad { background:var(--bad-bg); color:var(--bad); }
.note { color:var(--soft); margin:10px 0; }
.crumbs { color:var(--soft); margin:0 0 4px; font-size:13px; }
h2 { font-size:14px; font-weight:600; margin:22px 0 8px; }
.block { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin:0 0 8px; }
.block.quiet { background:var(--tint); border-color:transparent; }
.block.bad { border-color:var(--bad); }
.label { display:block; font-size:12px; color:var(--soft); margin:0 0 2px; }
pre { margin:0; white-space:pre-wrap; overflow-wrap:anywhere; font:12px/1.5 ui-monospace, Menlo, monospace; }
pre.words { font:14px/1.5 -apple-system, system-ui, sans-serif; }
summary { cursor:pointer; color:var(--soft); font-size:12px; }
details[open] > summary { margin-bottom:6px; }
.facts { display:flex; flex-wrap:wrap; gap:6px 18px; margin:0 0 6px; color:var(--soft); font-size:13px; }
.facts b { color:var(--text); font-weight:400; }
.columns { display:grid; grid-template-columns:minmax(0, 1.2fr) minmax(0, 1fr); gap:14px; align-items:start; }
@media (max-width: 800px) { .columns { grid-template-columns:minmax(0, 1fr); } nav.apps { display:none; } }
.list { margin:0; padding:0; list-style:none; }
.list li { padding:2px 0; overflow-wrap:anywhere; }
.list small { color:var(--soft); }
"""


def page(title: str, apps: list[str], body: str, app: str | None = None) -> str:
    """A whole page: the header, the list of apps down the left (with `app` marked), and `body`."""
    links = "".join(f'<a href="/{quote(name)}"{" class=here" if name == app else ""}>{e(name)}</a>' for name in apps)
    return (f"<!doctype html><html lang=en><head><meta charset=utf-8>"
            f"<meta name=viewport content='width=device-width, initial-scale=1'>"
            f"<title>{e(title)} · orchestra</title><style>{STYLE}</style></head><body>"
            f'<header><a href="/"><b>orchestra</b></a></header>'
            f'<div class=layout><nav class=apps>{links}</nav><main>{body}</main></div></body></html>')


def home(apps: list[tuple[str, dict]]) -> str:
    """Every app in a row with its totals (records.summarize): what `orchestra log` prints."""
    if not apps:
        return page("Apps", [], "<h1>Apps</h1><p class=note>No records yet. An app's calls show up here once it makes one.</p>")
    rows = "".join(
        f'<tr><td class=name><a href="/{quote(name)}">{e(name)}</a></td><td class=num>{totals["chats"]:,}</td>'
        f'<td class=num>{totals["tools"]:,}</td><td class=num>{tokens(totals["tokens"]["prompt"])}</td>'
        f'<td class=num>{tokens(totals["tokens"]["completion"])}</td><td class=num>{duration(totals["seconds"])}</td>'
        f'<td class=num>{_problems(totals)}</td><td class=when>{e((totals["last"] or "")[:16].replace("T", " "))}</td></tr>'
        for name, totals in apps)
    table = ("<table><tr><th>App</th><th class=num>Calls</th><th class=num>Tool runs</th><th class=num>Tokens in</th>"
             f"<th class=num>Tokens out</th><th class=num>Model time</th><th class=num>Problems</th><th>Last call</th></tr>{rows}</table>")
    return page("Apps", [name for name, _ in apps], f"<h1>Apps</h1>{table}")


def calls(app: str, apps: list[str], totals: dict, rows: list[dict], total: int) -> str:
    """An app's Calls tab: its totals, then `rows` (newest first), the latest of its `total` records.
    Each row: {"id", "time", "kind", "asked", "tokens_in", "tokens_out", "seconds", "outcome"}."""
    metrics = [("Calls", f"{totals['chats']:,}"), ("Tool runs", f"{totals['tools']:,}"),
               ("Tokens in", tokens(totals["tokens"]["prompt"])), ("Tokens out", tokens(totals["tokens"]["completion"])),
               ("Model time", duration(totals["seconds"])), ("Errors", f"{totals['errors']:,}"), ("Cut off", f"{totals['cut_off']:,}")]
    cards = "".join(f"<div class=metric><span>{label}</span><b>{value}</b></div>" for label, value in metrics)
    lines = "".join(_call_row(app, row) for row in rows)
    table = ("<table><tr><th>When</th><th>What was asked</th><th class=num>Tokens in</th><th class=num>out</th>"
             f"<th class=num>Took</th><th></th></tr>{lines}</table>")
    if len(rows) < total:
        note = (f'<p class=note>The latest {len(rows):,} of {count(total, "record")}. '
                f'<a href="/{quote(app)}?all"><u>Show all</u></a></p>')
    else:
        note = f"<p class=note>All {count(total, 'record')}.</p>"
    return page(app, apps, f"<h1>{e(app)}</h1>{_tabs(app, 'calls')}<div class=metrics>{cards}</div>{table}{note}", app)


def call(app: str, apps: list[str], record: dict, parent: dict | None) -> str:
    """One record opened: everything it holds, laid out. A model call: what was sent, then
    what came back. A tool run: the call it ran and its result; `parent` is the model call
    that asked for it (it holds the call), if it was found."""
    facts = [("When", record["time"][:19].replace("T", " ")), ("Took", duration(record["seconds"] or 0))]
    if record["kind"] == "chat":
        usage = record.get("usage") or {}
        facts[1:1] = [("Model", record["request"]["model"])]
        facts += [("Tokens in", f"{usage.get('prompt', 0):,} ({usage.get('cached', 0):,} cached)"),
                  ("Tokens out", f"{usage.get('completion', 0):,}")]
        body = _sent(record["request"]) + _came_back(record)
    else:
        facts += [("Approval", record.get("approval") or "not asked")]
        body = _tool_run(app, record, parent)
    shown = "".join(f"<span>{label} <b>{e(str(value))}</b></span>" for label, value in facts)
    symphony = record.get("symphony")
    if record.get("session"):
        shown += f'<span>Session <b><a href="{_session_link(app, record["session"], symphony)}"><u>{e(record["session"])}</u></a></b></span>'
    if symphony:
        shown += f'<span>Symphony <b><a href="{_symphony_link(app, symphony)}"><u>{e(symphony)}</u></a></b></span>'
    head = (f'<p class=crumbs><a href="/{quote(app)}">{e(app)}</a> / calls</p><h1>{e(record["id"])} {_pill(records.outcome(record))}</h1>'
            f"<div class=facts>{shown}</div>")
    if record["error"]:
        body = f'<div class="block bad"><span class=label>Error</span><pre>{e(record["error"])}</pre></div>' + body
    if record["metadata"]:
        body += f"<h2>The app's own notes (metadata)</h2><div class=block><pre>{e(_json(record['metadata']))}</pre></div>"
    if record["kind"] == "chat":  # as stored, but for images kept inside it: megabytes of data nobody can read
        record = {**record, "request": {**record["request"], "messages": records.without_images(record["request"]["messages"], "not shown")}}
    body += f"<h2>The whole record</h2><details class=block><summary>As stored</summary><pre>{e(_json(record))}</pre></details>"
    return page(record["id"], apps, head + body, app)


def _sent(request: dict) -> str:
    """A model call's request: each message in order (the system prompt folded shut: it's
    long and the same every call), then the tools it offered, if any."""
    blocks = []
    for message in records.without_images(request["messages"], "not shown"):  # a kept image is data, not something to read
        role, text = message.get("role", "?"), _content(message)
        for asked in message.get("tool_calls") or []:
            text += f"\n→ {asked['function']['name']} {asked['function']['arguments']}"
        if role == "system":
            blocks.append(f"<details class=block><summary>system prompt ({len(text):,} characters)</summary><pre class=words>{e(text)}</pre></details>")
        else:
            quiet = " quiet" if role == "user" else ""
            blocks.append(f'<div class="block{quiet}"><span class=label>{e(role)}</span><pre class=words>{e(text.strip())}</pre></div>')
    options = ", ".join(f"{key} {request[key]}" for key in ("temperature", "max_tokens") if key in request)
    if request.get("tools"):
        names = ", ".join(tool["function"]["name"] for tool in request["tools"])
        blocks.append(f"<details class=block><summary>tools offered: {e(names)}</summary><pre>{e(_json(request['tools']))}</pre></details>")
    return f"<h2>What was sent{' (' + e(options) + ')' if options else ''}</h2>" + "".join(blocks)


def _came_back(record: dict) -> str:
    response = record.get("response")
    if not response:
        return "<h2>What came back</h2><p class=note>Nothing: the call failed.</p>"
    blocks = []
    if response.get("reasoning"):
        blocks.append(f"<details class=block><summary>thinking ({len(response['reasoning']):,} characters)</summary>"
                      f"<pre class=words>{e(response['reasoning'])}</pre></details>")
    for ran in response.get("ran") or []:  # before the answer: that's the order they happened in
        blocks.append(_ran_during(ran))
    if response.get("content"):
        blocks.append(f"<div class=block><span class=label>answer</span><pre class=words>{e(response['content'])}</pre></div>")
    for asked in response.get("tool_calls") or []:
        blocks.append(f"<div class=block><span class=label>asked to run {e(asked['function']['name'])}</span>"
                      f"<pre>{e(_arguments(asked['function']['arguments']))}</pre></div>")
    why = response.get("finish_reason")
    return f"<h2>What came back{' (finished: ' + e(why) + ')' if why else ''}</h2>" + "".join(blocks)


def _ran_during(ran: dict) -> str:
    """One tool that ran inside a model call, which only Claude's do: what it was given and what
    it got back, the result folded shut when long. Either the model ran it itself (a web search),
    or it called one of the caller's tools and orchestra ran it."""
    result = ran.get("result") or ""
    if len(result) > MAX_RESULT:
        shown = f"<details><summary>result ({len(result):,} characters)</summary><pre class=words>{e(result)}</pre></details>"
    else:
        shown = f"<span class=label>result</span><pre class=words>{e(result)}</pre>" if result else "<span class=label>no result</span>"
    failed = " · failed" if ran.get("failed") else ""
    who = "run by orchestra, during the call" if ran.get("ran_by") == "orchestra" else "ran by the model itself"
    return (f'<div class="block{" bad" if failed else ""}"><span class=label>{who} · {e(str(ran.get("tool")))}{failed}</span>'
            f"<pre>{e(_json(ran.get('input')))}</pre>{shown}</div>")


def _tool_run(app: str, record: dict, parent: dict | None) -> str:
    ran = records.tool_call(record, parent)
    asked_by = (f'<p class=note>Asked for by the model call <a href="/{quote(app)}/calls/{quote(parent["id"])}"><u>{e(parent["id"])}</u></a>.</p>'
                if parent else "")
    what = (f"<div class=block><span class=label>{e(ran['name'])}</span><pre>{e(_arguments(ran['arguments']))}</pre></div>"
            if ran else "<p class=note>The call it ran isn't on record (the model call that asked for it wasn't found).</p>")
    result = record.get("result")
    shown = f"<div class=block><pre>{e(result)}</pre></div>" if result else "<p class=note>No result.</p>"
    return f"<h2>What ran</h2>{asked_by}{what}<h2>Its result</h2>{shown}"


def _content(message: dict) -> str:
    """A message's text. It's usually a string; the other OpenAI form is a list of parts."""
    content = message.get("content")
    return content if isinstance(content, str) else "" if content is None else _json(content)


def _arguments(arguments: str) -> str:
    """A tool call's arguments, laid out: they're a JSON string as the model wrote it, shown
    as written if it isn't valid JSON (a cut-off call's isn't)."""
    try:
        return _json(json.loads(arguments))
    except ValueError:
        return arguments


def _json(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _pill(outcome: str) -> str:
    """The mark beside a record that went wrong (pages decide the look; records.outcome the word)."""
    return {"error": '<span class="pill bad">error</span>', "cut off": '<span class="pill warn">cut off</span>'}.get(outcome, "")


def sessions(app: str, apps: list[str], rows: list[dict]) -> str:
    """An app's Sessions tab: `rows`, newest first, each {"id", "agent", "created", "turns" (tracer.read_turns)}."""
    if not rows:
        body = "<p class=note>No sessions. This app has only made single calls so far.</p>"
    else:
        lines = "".join(_session_row(f"/{quote(app)}/sessions", row) for row in rows)
        body = f"<table><tr><th>Started</th><th>Agent</th><th>First asked</th><th class=num>Turns</th><th></th></tr>{lines}</table>"
    return page(f"{app} sessions", apps, f"<h1>{e(app)}</h1>{_tabs(app, 'sessions')}{body}", app)


def session(app: str, apps: list[str], meta: dict, turns: list[dict], by_id: dict[str, dict]) -> str:
    """One session, turn by turn. `meta`: its session.json. `turns`: tracer.read_turns. `by_id`:
    the session's records by id; each step shows what its record holds, and links to it."""
    facts = [("Agent", meta["agent"]), ("Started", meta["created"][:19].replace("T", " ")), ("Turns", len(turns))]
    if meta.get("symphony"):  # a symphony's session: the way back is through the symphony
        home = _symphony_link(app, meta["symphony"])
        crumbs = f'<a href="/{quote(app)}/symphonies">symphonies</a> / <a href="{home}">{e(meta["symphony"])}</a> / sessions'
    else:
        crumbs = f'<a href="/{quote(app)}/sessions">sessions</a>'
    head = (f'<p class=crumbs><a href="/{quote(app)}">{e(app)}</a> / {crumbs}</p>'
            f"<h1>{e(meta['id'])}</h1><div class=facts>"
            + "".join(f"<span>{label} <b>{e(str(value))}</b></span>" for label, value in facts) + "</div>")
    body = "".join(_turn(app, turn, by_id) for turn in turns) or "<p class=note>No turns yet.</p>"
    return page(meta["id"], apps, head + body, app)


def _session_row(base: str, row: dict) -> str:
    turns = row["turns"]
    asked = " ".join(turns[0]["task"].split()) if turns else ""
    if len(asked) > MAX_ASKED:
        asked = asked[:MAX_ASKED] + "…"
    return (f'<tr><td class=when>{e(row["created"][:19].replace("T", " "))}</td><td class=name>{e(row["agent"])}</td>'
            f'<td class=asked><a href="{base}/{quote(row["id"])}">{e(asked) or "(no turns)"}</a></td>'
            f'<td class=num>{len(turns)}</td><td>{_turn_pill(turns[-1]["outcome"]) if turns else ""}</td></tr>')


def _turn_pill(outcome: str | None) -> str:
    """The mark beside a turn that didn't end with an answer. No turn_end at all: it's still
    running, or was killed."""
    if outcome == "answered":
        return ""
    return f'<span class="pill {"bad" if outcome == "crashed" else "warn"}">{e(outcome or "no end")}</span>'


def _turn(app: str, turn: dict, by_id: dict[str, dict]) -> str:
    blocks = [f'<div class="block quiet"><span class=label>asked</span><pre class=words>{e(turn["task"])}</pre></div>']
    for step in turn["steps"]:
        record = by_id.get(step["record"])
        if step["kind"] == "compaction":
            blocks.append(_compaction_step(app, step, record))
            continue
        if record is None:
            blocks.append(f"<p class=note>{e(step['kind'])}: its record ({e(str(step['record']))}) isn't in the log.</p>")
            continue
        link = f'<a href="/{quote(app)}/calls/{quote(record["id"])}"><u>open</u></a>'
        took = duration(record["seconds"] or 0)
        if step["kind"] == "model_call":
            blocks.append(_model_step(record, f"{took} · {link}"))
        else:
            blocks.append(_tool_step(record, by_id.get(record["parent"]), f"{took} · {link}"))
    if turn["error"]:
        blocks.append(f'<div class="block bad"><span class=label>The turn crashed</span><pre>{e(turn["error"])}</pre></div>')
    for note in turn["notes"]:  # added after this turn with no model call (Conversation.note)
        when = note["time"][:16].replace("T", " ")
        blocks.append(f'<div class="block quiet"><span class=label>note · {e(when)}</span><pre class=words>{e(note["text"])}</pre></div>')
    return f"<h2>Turn {turn['turn']} {_turn_pill(turn['outcome'])}</h2>" + "".join(blocks)


def _compaction_step(app: str, step: dict, record: dict | None) -> str:
    """Where a session was compacted: from here on the model is sent this summary in place of
    the messages it stands for (compaction.py). The messages themselves are all still kept."""
    if step.get("failed"):
        return f'<div class="block quiet"><span class=label>compaction didn\'t happen</span><pre class=words>{e(step["failed"])}</pre></div>'
    summary = ((record or {}).get("response") or {}).get("content") or "(the summary call's record isn't in the log)"
    link = f' · <a href="/{quote(app)}/calls/{quote(record["id"])}"><u>open</u></a>' if record else ""
    return (f'<div class="block quiet"><span class=label>compacted · {e(str(step.get("folded")))} earlier messages are now sent '
            f'as this summary{link}</span><pre class=words>{e(summary)}</pre></div>')


def _model_step(record: dict, aside: str) -> str:
    """One model call inside a turn: its thinking folded shut, then what it said. The tool
    calls it asked for aren't listed here: each one's run is a step of its own (the next ones
    for the local model; the ones before it for Claude, which calls its tools during the call).
    What Claude ran by itself (a web search) has no step, so it is shown here. (A call that failed
    isn't a step: the trace only lists calls that came back, and the turn shows the crash.)"""
    response = record.get("response") or {}
    parts = []
    if response.get("reasoning"):
        parts.append(f"<details><summary>thinking ({len(response['reasoning']):,} characters)</summary>"
                     f"<pre class=words>{e(response['reasoning'])}</pre></details>")
    parts += [_ran_during(ran) for ran in response.get("ran") or [] if ran.get("ran_by") != "orchestra"]
    if response.get("content"):
        parts.append(f"<pre class=words>{e(response['content'])}</pre>")
    if records.outcome(record) == "cut off":
        parts.append('<span class="pill warn">cut off</span>')
    return f'<div class=block><span class=label>model · {aside}</span>{"".join(parts)}</div>'


def _tool_step(record: dict, parent: dict | None, aside: str) -> str:
    """One tool run inside a turn: the call (from the model call that asked for it) and its
    result, folded shut when long."""
    ran = records.tool_call(record, parent)
    name = e(ran["name"]) if ran else "tool"
    arguments = f"<pre>{e(_arguments(ran['arguments']))}</pre>" if ran else ""
    result = record.get("result") or ""
    if len(result) > MAX_RESULT:
        shown = f"<details><summary>result ({len(result):,} characters)</summary><pre>{e(result)}</pre></details>"
    else:
        shown = f"<span class=label>result</span><pre>{e(result)}</pre>" if result else ""
    approval = e(record.get("approval") or "not asked")
    return f"<div class=block><span class=label>{name} · {approval} · {aside}</span>{arguments}{shown}</div>"


def symphonies(app: str, apps: list[str], rows: list[dict]) -> str:
    """An app's Symphonies tab: `rows`, by name, each {"name", "agents", "created", "links", "sessions"}
    (the last two are counts)."""
    if not rows:
        body = "<p class=note>No symphonies. An app makes one with Symphony.create().</p>"
    else:
        lines = "".join(
            f'<tr><td class=name><a href="{_symphony_link(app, row["name"])}">{e(row["name"])}</a></td>'
            f'<td>{e(", ".join(row["agents"]))}</td><td class=num>{row["sessions"]:,}</td><td class=num>{row["links"]:,}</td>'
            f'<td class=when>{e(row["created"][:16].replace("T", " "))}</td></tr>' for row in rows)
        body = ("<table><tr><th>Symphony</th><th>Agents</th><th class=num>Sessions</th><th class=num>Links</th>"
                f"<th>Created</th></tr>{lines}</table>")
    return page(f"{app} symphonies", apps, f"<h1>{e(app)}</h1>{_tabs(app, 'symphonies')}{body}", app)


def symphony(app: str, apps: list[str], name: str, agents: list[str], created: str, conductor: str,  # noqa: PLR0913 (one input per part of the page)
             files: list[tuple[str, bool]], links: list[dict], session_rows: list[dict]) -> str:
    """One symphony: its guide (CONDUCTOR.md, whole), its content files, its links, its sessions.
    `files`: (path inside content/, whether agents can only read it). `links`: as Symphony.links
    gives them. `session_rows`: as for sessions()."""
    home = _symphony_link(app, name)
    head = (f'<p class=crumbs><a href="/{quote(app)}">{e(app)}</a> / <a href="/{quote(app)}/symphonies">symphonies</a></p>'
            f"<h1>{e(name)}</h1><div class=facts><span>Agents <b>{e(', '.join(agents) or 'none')}</b></span>"
            f"<span>Created <b>{e(created[:16].replace('T', ' '))}</b></span></div>")
    guide = f"<div class=block><span class=label>CONDUCTOR.md</span><pre class=words>{e(conductor.strip())}</pre></div>"
    listed = "".join(f'<li><a href="{home}/content/{quote(path)}">{e(path)}</a>'
                     f'{" <small>read-only</small>" if read_only else ""}</li>' for path, read_only in files)
    content = f"<div class=block><span class=label>Content</span><ul class='list mono'>{listed or '<li><small>no other files</small></li>'}</ul></div>"
    pointed = "".join(f"<li>{e(link['name'])} <small>{e(link['kind'])}, {'agents can change it' if link['writable'] else 'read-only'}</small>"
                      f"<br><span class=mono>{e(link['target'])}</span></li>" for link in links)
    linked = f"<div class=block><span class=label>Links</span><ul class=list>{pointed or '<li><small>none</small></li>'}</ul></div>"
    if session_rows:
        lines = "".join(_session_row(f"{home}/sessions", row) for row in session_rows)
        past = f"<table><tr><th>Started</th><th>Agent</th><th>First asked</th><th class=num>Turns</th><th></th></tr>{lines}</table>"
    else:
        past = "<p class=note>No sessions yet.</p>"
    body = f"<div class=columns><div>{guide}</div><div>{content}{linked}</div></div><h2>Sessions</h2>{past}"
    return page(name, apps, head + body, app)


def content_file(app: str, apps: list[str], name: str, path: str, text: str | None) -> str:
    """One of a symphony's content files, as text. `text` is None for a file that isn't text."""
    head = (f'<p class=crumbs><a href="/{quote(app)}">{e(app)}</a> / <a href="/{quote(app)}/symphonies">symphonies</a> / '
            f'<a href="{_symphony_link(app, name)}">{e(name)}</a> / content</p><h1>{e(path)}</h1>')
    if text is None:
        body = "<p class=note>This file isn't text, so it isn't shown.</p>"
    else:
        cut = f"<p class=note>The first {MAX_FILE:,} of its {len(text):,} characters.</p>" if len(text) > MAX_FILE else ""
        body = f"<div class=block><pre>{e(text[:MAX_FILE])}</pre></div>{cut}" if text else "<p class=note>The file is empty.</p>"
    return page(path, apps, head + body, app)


def _symphony_link(app: str, name: str) -> str:
    return f"/{quote(app)}/symphonies/{quote(name)}"


def _session_link(app: str, session_id: str, symphony: str | None) -> str:
    """A session's page: under its symphony if it has one, else under the app."""
    base = f"{_symphony_link(app, symphony)}/sessions" if symphony else f"/{quote(app)}/sessions"
    return f"{base}/{quote(session_id)}"


def not_found(apps: list[str], what: str) -> str:
    return page("Not found", apps, f"<h1>Not found</h1><p class=note>{e(what)}</p>")


def failed(apps: list[str], what: str) -> str:
    """Something couldn't be read (a damaged log line, say): shown, with where, rather than hidden."""
    return page("Can't show this", apps, f"<h1>Can't show this</h1><p class=note>{e(what)}</p>")


def _tabs(app: str, here: str) -> str:
    tabs = [("calls", "Calls", f"/{quote(app)}"), ("sessions", "Sessions", f"/{quote(app)}/sessions"),
            ("symphonies", "Symphonies", f"/{quote(app)}/symphonies")]
    return "<div class=tabs>" + "".join(
        f'<a href="{link}"{" class=here" if key == here else ""}>{label}</a>' for key, label, link in tabs) + "</div>"


def _call_row(app: str, row: dict) -> str:
    asked = " ".join(row["asked"].split())  # one line: a prompt's line breaks would otherwise be shown as-is
    if len(asked) > MAX_ASKED:
        asked = asked[:MAX_ASKED] + "…"
    if row["kind"] == "tool":
        asked, numbers = "tool run", "<td class=num></td><td class=num></td>"
    else:
        numbers = f'<td class=num>{row["tokens_in"]:,}</td><td class=num>{row["tokens_out"]:,}</td>'
    pill = _pill(row["outcome"]) or ("<span class=pill>tool</span>" if row["kind"] == "tool" else "")
    link = f"/{quote(app)}/calls/{quote(row['id'])}"
    return (f'<tr><td class=when>{e(row["time"][:19].replace("T", " "))}</td>'
            f'<td class=asked><a href="{link}">{e(asked) or "(nothing)"}</a></td>{numbers}'
            f'<td class=num>{duration(row["seconds"])}</td><td>{pill}</td></tr>')


def _problems(totals: dict) -> str:
    parts = []
    if totals["errors"]:
        parts.append(f'<span class="pill bad">{count(totals["errors"], "error")}</span>')
    if totals["cut_off"]:
        parts.append(f'<span class="pill warn">{totals["cut_off"]:,} cut off</span>')
    return " ".join(parts)
