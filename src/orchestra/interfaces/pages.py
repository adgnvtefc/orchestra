"""Pages: the HTML the UI shows (ui.py serves it). Each function takes data that's already
been read and returns one whole page as text. Nothing here reads a file or speaks HTTP.

Every piece of text that comes from a record, a file or a URL goes through e() (html.escape)
before it's put in a page, so a prompt that contains "<script>" is shown, never run. There's
no JavaScript at all: every click is a plain link, and anything that opens is a <details>.
"""

import json
from html import escape as e
from urllib.parse import quote

from orchestra.interfaces.wording import count, duration, tokens

MAX_ASKED = 160  # a call's row shows this much of what was asked; the whole of it is on the call's own page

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


def call(app: str, apps: list[str], record: dict, outcome: str, parent: dict | None, ran: dict | None) -> str:
    """One record opened: everything it holds, laid out (its fields are records.py's format).
    A model call: what was sent, then what came back. A tool run: the call it ran (`ran`:
    records.tool_call, from `parent`, the model call that asked for it) and its result.
    `outcome`: records.outcome(record)."""
    facts = [("When", record["time"][:19].replace("T", " ")), ("Took", duration(record["seconds"] or 0))]
    if record["kind"] == "chat":
        usage = record.get("usage") or {}
        facts[1:1] = [("Model", record["request"]["model"])]
        facts += [("Tokens in", f"{usage.get('prompt', 0):,} ({usage.get('cached', 0):,} cached)"),
                  ("Tokens out", f"{usage.get('completion', 0):,}")]
        body = _sent(record["request"]) + _came_back(record)
    else:
        facts += [("Approval", record.get("approval") or "not asked")]
        body = _tool_run(app, record, parent, ran)
    for key, label in (("session", "Session"), ("symphony", "Symphony")):
        if record.get(key):
            facts.append((label, record[key]))
    head = (f'<p class=crumbs><a href="/{quote(app)}">{e(app)}</a> / calls</p><h1>{e(record["id"])} {_pill(outcome)}</h1>'
            "<div class=facts>" + "".join(f"<span>{label} <b>{e(str(value))}</b></span>" for label, value in facts) + "</div>")
    if record["error"]:
        body = f'<div class="block bad"><span class=label>Error</span><pre>{e(record["error"])}</pre></div>' + body
    if record["metadata"]:
        body += f"<h2>The app's own notes (metadata)</h2><div class=block><pre>{e(_json(record['metadata']))}</pre></div>"
    body += f"<h2>The whole record</h2><details class=block><summary>As stored</summary><pre>{e(_json(record))}</pre></details>"
    return page(record["id"], apps, head + body, app)


def _sent(request: dict) -> str:
    """A model call's request: each message in order (the system prompt folded shut: it's
    long and the same every call), then the tools it offered, if any."""
    blocks = []
    for message in request["messages"]:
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
    if response.get("content"):
        blocks.append(f"<div class=block><span class=label>answer</span><pre class=words>{e(response['content'])}</pre></div>")
    for asked in response.get("tool_calls") or []:
        blocks.append(f"<div class=block><span class=label>asked to run {e(asked['function']['name'])}</span>"
                      f"<pre>{e(_arguments(asked['function']['arguments']))}</pre></div>")
    why = response.get("finish_reason")
    return f"<h2>What came back{' (finished: ' + e(why) + ')' if why else ''}</h2>" + "".join(blocks)


def _tool_run(app: str, record: dict, parent: dict | None, ran: dict | None) -> str:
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


def not_found(apps: list[str], what: str) -> str:
    return page("Not found", apps, f"<h1>Not found</h1><p class=note>{e(what)}</p>")


def failed(apps: list[str], what: str) -> str:
    """Something couldn't be read (a damaged log line, say): shown, with where, rather than hidden."""
    return page("Can't show this", apps, f"<h1>Can't show this</h1><p class=note>{e(what)}</p>")


def _tabs(app: str, here: str) -> str:
    # one tab so far; Sessions and Symphonies are added as their pages are built
    tabs = [("calls", "Calls", f"/{quote(app)}")]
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
