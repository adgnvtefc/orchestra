"""UI: a web page that shows what orchestra holds, in a browser (`orchestra ui`). Show-only:
nothing here starts a session, calls a model or changes a file.

    GET /                 every app with its totals
    GET /<app>            the app's totals and its latest calls (add ?all for every one)
    GET /<app>/calls/<id> one record opened: what was sent and what came back, or a tool run's result
    GET /<app>/sessions   the app's sessions, newest first
    GET /<app>/sessions/<id>   one session, turn by turn: what was asked, each model call and tool run
    GET /<app>/symphonies                          the app's symphonies
    GET /<app>/symphonies/<name>                   one symphony: CONDUCTOR.md, content files, links, sessions
    GET /<app>/symphonies/<name>/content/<path>    one of its content files, as text
    GET /<app>/symphonies/<name>/sessions/<id>     one of its sessions, turn by turn
    GET /health           "ok" (for monitor-hub)

It shows every prompt and answer, so it listens on 127.0.0.1 only (this Mac) and answers only
requests addressed to it by that name (see Handler._check_host). There's no sign-in: anyone
who can open a browser on this Mac can read it.

This module speaks HTTP and decides which data a page needs. Reading the data is its owners'
job (records.py, session.py, tracer.py, symphony.py), and the HTML is pages.py's.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from pathlib import Path

from orchestra import records, symphony
from orchestra.interfaces import pages
from orchestra.orchestrator import sessions_dir
from orchestra.session import list_sessions, trace_path
from orchestra.tracer import read_turns

DEFAULT_PORT = 8002  # the gateway's port (8001), plus one
# How many parts a page's address has: /<app>/<section>/<item>, and inside a symphony, <section>/<item>.
ITEM, ITEM_IN_SYMPHONY = 3, 2
LATEST = 200  # an app's page shows this many of its latest records, unless asked for all

# No scripts, no outside resources: even if some text got past pages.e(), a browser wouldn't run it.
CONTENT_POLICY = "default-src 'none'; style-src 'unsafe-inline'"


class NotFoundError(Exception):
    """The address names nothing: answered with a 404 page saying what's missing."""


class Handler(BaseHTTPRequestHandler):
    timeout = 60  # seconds a connection may sit idle before it's dropped

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/health":
            return self._send(200, "ok", "text/plain")
        if not self._host_is_ours():
            return self._send(403, "This is orchestra's UI: open it as http://127.0.0.1 or http://localhost.", "text/plain")
        apps = known_apps()
        try:
            html = self._page(url.path, url.query, apps)
        except NotFoundError as missing:
            return self._send(404, pages.not_found(apps, str(missing)))
        except ValueError as damaged:  # a log line that isn't a record: records.read says which file and line
            return self._send(500, pages.failed(apps, str(damaged)))
        self._send(200, html)

    def _page(self, path: str, query: str, apps: list[str]) -> str:
        """The page at `path`: its parts say which (see the module docstring)."""
        parts = [unquote(part) for part in path.split("/") if part]
        if not parts:
            return pages.home([(app, records.summarize(records.read(app))) for app in apps])
        app = parts[0]
        if app not in apps:
            raise NotFoundError(f"There's no app called {app!r}.")
        if len(parts) == 1:
            return self._calls(app, apps, everything="all" in query.split("&"))
        if len(parts) == ITEM and parts[1] == "calls":
            return self._call(app, apps, parts[2])
        if parts[1:] == ["sessions"]:
            return self._sessions(app, apps)
        if len(parts) == ITEM and parts[1] == "sessions":
            return self._session(app, apps, sessions_dir(app), parts[2])
        if parts[1:] == ["symphonies"]:
            return self._symphonies(app, apps)
        if len(parts) >= ITEM and parts[1] == "symphonies":
            return self._symphony(app, apps, parts[2], parts[3:])
        raise NotFoundError(f"There's no page at {path}.")

    def _calls(self, app: str, apps: list[str], everything: bool) -> str:
        every = list(records.read(app))
        shown = every if everything else every[-LATEST:]
        rows = [{"id": r["id"], "time": r["time"], "kind": r["kind"], "seconds": r["seconds"] or 0,
                 "asked": records.asked(r) if r["kind"] == "chat" else "",
                 "tokens_in": (r.get("usage") or {}).get("prompt", 0),
                 "tokens_out": (r.get("usage") or {}).get("completion", 0),
                 "outcome": records.outcome(r)} for r in reversed(shown)]
        return pages.calls(app, apps, records.summarize(every), rows, total=len(every))

    def _call(self, app: str, apps: list[str], record_id: str) -> str:
        record = records.find(record_id)
        if record is None or record["app"] != app:
            raise NotFoundError(f"{app} has no record {record_id!r}.")
        parent = records.find(record["parent"]) if record["parent"] else None
        return pages.call(app, apps, record, parent)

    def _sessions(self, app: str, apps: list[str]) -> str:
        return pages.sessions(app, apps, session_rows(sessions_dir(app)))

    def _session(self, app: str, apps: list[str], root: Path, session_id: str) -> str:
        """One session kept in `root` (the app's sessions, or a symphony's)."""
        meta = next((meta for meta in list_sessions(root) if meta["id"] == session_id), None)
        if meta is None:
            raise NotFoundError(f"There's no session {session_id!r} there.")
        by_id = {record["id"]: record for record in records.read(app) if record["session"] == session_id}
        return pages.session(app, apps, meta, read_turns(trace_path(root, session_id)), by_id)

    def _symphonies(self, app: str, apps: list[str]) -> str:
        opened = [symphony.Symphony.open(name, app=app) for name in symphony.list_symphonies(app)]
        rows = [{"name": s.name, "agents": s.agents, "created": s.created, "links": len(s.links),
                 "sessions": len(list_sessions(s.sessions_dir))} for s in opened]
        return pages.symphonies(app, apps, rows)

    def _symphony(self, app: str, apps: list[str], name: str, rest: list[str]) -> str:
        """A symphony's own page, or (`rest`) one of its content files or sessions."""
        try:
            opened = symphony.Symphony.open(name, app=app)
            if rest[:1] == ["content"] and len(rest) > 1:
                path = "/".join(rest[1:])
                return pages.content_file(app, apps, name, path, text_of(opened.content_file(path)))
        except (FileNotFoundError, ValueError) as missing:  # ValueError: not a name a symphony can have
            raise NotFoundError(str(missing)) from None
        if len(rest) == ITEM_IN_SYMPHONY and rest[0] == "sessions":
            return self._session(app, apps, opened.sessions_dir, rest[1])
        if rest:
            raise NotFoundError(f"There's no page at /{app}/symphonies/{name}/{'/'.join(rest)}.")
        files = [(path, path.startswith(f"{symphony.STATIC_DIR}/")) for path in opened.files()]  # (path, read-only?)
        return pages.symphony(app, apps, opened.name, opened.agents, opened.created, opened.conductor,
                              files, opened.links, session_rows(opened.sessions_dir))

    def _host_is_ours(self) -> bool:
        """Whether the request was addressed to this Mac by a local name. A web page somewhere
        else can't read this one, unless it tricks the browser into treating its own name as
        this address (DNS rebinding); then the Host header is that page's name, and we refuse."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost", "[::1]")

    def _send(self, status: int, body: str, content_type: str = "text/html; charset=utf-8"):
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Security-Policy", CONTENT_POLICY)
        self.send_header("Cache-Control", "no-store")  # pages hold prompts and answers: not kept by the browser
        self.end_headers()
        self.wfile.write(data)


def known_apps() -> list[str]:
    """Every app there's something to show for: those with records, and those with symphonies."""
    return sorted({*records.apps(), *symphony.apps()})


def session_rows(root: Path) -> list[dict]:
    """The sessions kept in `root`, newest first, as a sessions table wants them: each one's
    session.json plus its turns."""
    return [{**meta, "turns": read_turns(trace_path(root, meta["id"]))} for meta in list_sessions(root)]


def text_of(file: Path) -> str | None:
    """A file's text, or None if it isn't text."""
    try:
        return file.read_text()
    except UnicodeDecodeError:
        return None


class Server(ThreadingHTTPServer):
    daemon_threads = True  # a request still in flight doesn't keep the process alive on exit


def make_server(port: int = DEFAULT_PORT) -> Server:
    """The UI, listening on 127.0.0.1:`port` (this Mac only). Call serve_forever() on it."""
    return Server(("127.0.0.1", port), Handler)
