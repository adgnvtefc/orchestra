"""Pages: the HTML the UI shows (ui.py serves it). Each function takes data that's already
been read and returns one whole page as text. Nothing here reads a file or speaks HTTP.

Every piece of text that comes from a record, a file or a URL goes through e() (html.escape)
before it's put in a page, so a prompt that contains "<script>" is shown, never run. There's
no JavaScript at all: every click is a plain link, and anything that opens is a <details>.
"""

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
    lines = "".join(_call_row(row) for row in rows)
    table = ("<table><tr><th>When</th><th>What was asked</th><th class=num>Tokens in</th><th class=num>out</th>"
             f"<th class=num>Took</th><th></th></tr>{lines}</table>")
    if len(rows) < total:
        note = (f'<p class=note>The latest {len(rows):,} of {count(total, "record")}. '
                f'<a href="/{quote(app)}?all"><u>Show all</u></a></p>')
    else:
        note = f"<p class=note>All {count(total, 'record')}.</p>"
    return page(app, apps, f"<h1>{e(app)}</h1>{_tabs(app, 'calls')}<div class=metrics>{cards}</div>{table}{note}", app)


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


def _call_row(row: dict) -> str:
    asked = " ".join(row["asked"].split())  # one line: a prompt's line breaks would otherwise be shown as-is
    if len(asked) > MAX_ASKED:
        asked = asked[:MAX_ASKED] + "…"
    if row["kind"] == "tool":
        asked, numbers = "tool run", "<td class=num></td><td class=num></td>"
    else:
        numbers = f'<td class=num>{row["tokens_in"]:,}</td><td class=num>{row["tokens_out"]:,}</td>'
    pill = {"error": '<span class="pill bad">error</span>', "cut off": '<span class="pill warn">cut off</span>'}.get(row["outcome"], "")
    if row["kind"] == "tool" and not pill:
        pill = "<span class=pill>tool</span>"
    return (f'<tr><td class=when>{e(row["time"][:19].replace("T", " "))}</td><td class=asked>{e(asked)}</td>{numbers}'
            f'<td class=num>{duration(row["seconds"])}</td><td>{pill}</td></tr>')


def _problems(totals: dict) -> str:
    parts = []
    if totals["errors"]:
        parts.append(f'<span class="pill bad">{count(totals["errors"], "error")}</span>')
    if totals["cut_off"]:
        parts.append(f'<span class="pill warn">{totals["cut_off"]:,} cut off</span>')
    return " ".join(parts)
