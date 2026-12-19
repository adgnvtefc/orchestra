"""Gateway: the chat layer over HTTP, so any app in any language gets recorded calls (R15).

    POST /<app>/v1/chat/completions             one model call: chat(app=<app>, ...), recorded under <app>
    POST /<app>/ephemeral/v1/chat/completions   the same, recorded nowhere (R5): not even a log line
    GET  /<app>/v1/models                       the models on offer: the model server's own list, then
                                                Claude's (not a call: nothing to record); clients like
                                                chaos check it first
    POST /<app>/symphonies                      {"name", "agents", "conductor"}: make the symphony if it isn't there
    POST /<app>/symphonies/<name>/sessions      {"agent", "project", "message"}: a new session, and its first turn
    POST /<app>/symphonies/<name>/sessions/<id>/turns   {"message"}: one more turn
    POST /<app>/symphonies/<name>/sessions/<id>/notes   {"text"}: a message added without a turn
                                                (hosting.py: sessions that run here, for apps that aren't Python)
    GET  /health                                "ok", or "issues: ..." after a call failed (for monitor-hub)
    GET  /api/tile                              today's numbers as JSON, for monitor-hub's tile: no key, nothing from a call

An app uses the gateway exactly like the model server, with one change, its base URL:

    OpenAI(base_url="http://127.0.0.1:8001/textbot/v1", api_key=<the model server's key>)

The request is an OpenAI chat-completions body; the response is the model server's own,
unchanged (Reply.raw), with the call's record id in the X-Orchestra-Record header. A model
named "claude:<model>" is answered by Claude instead (providers/claude_cli.py), in the same
shape; what Claude looked up is in the record, not in the response.

This module only speaks HTTP. Making the call and recording it is chat()'s job; checking
the key and turning a failed call into an HTTP error is the provider's, the only code that
knows the server.
"""

import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from orchestra import hosting, records
from orchestra.calls import chat
from orchestra.providers import MissingAPIKey, accepts_key, error_response, models, omlx

DEFAULT_PORT = 8001  # the model server's port (8000), plus one
MAX_BODY = 16 * 1024 * 1024  # a long conversation is a few hundred KB; this is far past any real one

# What a request may contain. Anything else is refused, not silently dropped: the record
# has to say exactly what was sent, and a dropped option would quietly change the answer.
REQUIRED = ("model", "messages")
OPTIONS = ("temperature", "max_tokens", "tools")  # passed to the model as given
# Also accepted: "metadata" (kept with the record, never sent to the model: the app's own
# notes, as in chat(metadata=...)), and "stream", but only false (streaming isn't built).
ACCEPTED = (*REQUIRED, *OPTIONS, "metadata", "stream")

# /<app>[/ephemeral]/v1/<endpoint>: the one place that knows the gateway's URL format
_PATH = re.compile(r"/([^/]+)(/ephemeral)?/v1/(chat/completions|models)")
_METHODS = {"chat/completions": "POST", "models": "GET"}
# /<app>/symphonies[/<name>/sessions[/<id>/turns|notes]]: the sessions hosting.py runs
_HOSTED = re.compile(r"/([^/]+)/symphonies(?:/([^/]+)/sessions(?:/([^/]+)/(turns|notes))?)?")


class RefusedError(Exception):
    """A request the gateway answers with an error before any model call: (status, message)."""

    def __init__(self, status: int, message: str, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind


def is_ephemeral(path: str) -> bool:
    """Whether a request's path asks for ephemeral, known before anything else is checked, so even
    a refused ephemeral request leaves no log line."""
    match = _PATH.fullmatch(path.split("?", 1)[0])
    return bool(match and match[2])


def parse_path(method: str, path: str) -> tuple[str, bool, str]:
    """(app, ephemeral, endpoint) for a request: POST /<app>/v1/chat/completions ->
    (<app>, False, "chat/completions"), GET /<app>/ephemeral/v1/models -> (<app>, True, "models").
    RefusedError (404) for anything else, including the right path with the wrong method."""
    match = _PATH.fullmatch(path.split("?", 1)[0])
    if not match or _METHODS[match[3]] != method:
        raise RefusedError(404, f"no such endpoint: {method} {path} (try POST /<app>/v1/chat/completions)", "not_found")
    try:
        records.check_app(match[1])
    except ValueError as error:
        raise RefusedError(404, str(error), "not_found") from None
    return match[1], match[2] is not None, match[3]


def chat_arguments(body: bytes) -> dict:
    """An OpenAI chat-completions body as chat()'s keyword arguments (all but app). RefusedError (400) if
    it isn't one, or asks for something the gateway can't do faithfully."""
    try:
        data = json.loads(body)
    except ValueError:
        raise RefusedError(400, "the body isn't valid JSON") from None
    if not isinstance(data, dict):
        raise RefusedError(400, "the body must be a JSON object")
    unsupported = sorted(set(data) - set(ACCEPTED))
    if unsupported:
        raise RefusedError(400, f"unsupported: {', '.join(unsupported)}. The gateway accepts {', '.join(ACCEPTED)}")
    if data.get("stream"):
        raise RefusedError(400, "streaming isn't supported by the gateway yet: send stream: false")
    missing = [key for key in REQUIRED if key not in data]
    if missing:
        raise RefusedError(400, f"missing: {', '.join(missing)}")
    if not isinstance(data["model"], str) or not isinstance(data["messages"], list):
        raise RefusedError(400, "model must be a string and messages a list")
    metadata = data.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise RefusedError(400, "metadata must be an object")
    return {"model": data["model"], "messages": data["messages"], "metadata": metadata,
            **{key: data[key] for key in OPTIONS if key in data}}


def is_hosted(path: str) -> bool:
    """Whether `path` is one of the symphony paths."""
    return bool(_HOSTED.fullmatch(path.split("?", 1)[0]))


def hosted(path: str, body: bytes) -> dict:
    """What a POST to one of the symphony paths answers. The body's fields are the hosting
    function's own arguments, so a missing or extra one is refused (400)."""
    app, name, session_id, what = _HOSTED.fullmatch(path.split("?", 1)[0]).groups()
    try:
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("the body must be a JSON object")
        records.check_app(app)
        if name is None:
            return hosting.open_symphony(app, **data)
        if session_id is None:
            return hosting.start(app, name, **data)
        return (hosting.turn if what == "turns" else hosting.note)(app, name, session_id, **data)
    except FileNotFoundError as missing:
        raise RefusedError(404, str(missing), "not_found") from None
    except (ValueError, TypeError) as wrong:  # TypeError: a field the function doesn't take, or one missing
        raise RefusedError(400, str(wrong)) from None


class Handler(BaseHTTPRequestHandler):
    server_version = "orchestra-gateway"
    ephemeral = False  # set from the path first thing: then this request leaves no trace, not even a log line
    # Seconds a client may take to send its request. Without it, a body shorter than its
    # Content-Length would hold this request's thread forever.
    timeout = 60

    def do_GET(self):
        if self.path == "/health":  # no key: it says only whether the gateway is doing its job
            self._send(200, self.server.health().encode(), "text/plain")
            return
        if self.path == "/api/tile":  # no key either: counts and times only (records.day_summary says which).
            try:                      # monitor-hub draws its tile from this shape: change it and the hub has to change too
                self._send_json(200, records.day_summary())
            except ValueError as damaged:  # a log line that isn't a record: says which file, nothing from it
                self._send(500, str(damaged).encode(), "text/plain")
            return
        self.ephemeral = is_ephemeral(self.path)
        try:
            self._check_key()
            parse_path("GET", self.path)
            listed = models()
        except RefusedError as refused:
            self._refuse(refused)
        except MissingAPIKey as error:
            self._refuse(RefusedError(500, str(error), "server_error"))
        except Exception as error:  # the model server didn't answer
            self._send_error(*error_response(error))
        else:
            self._send_json(200, listed)

    def do_POST(self):
        self.ephemeral = is_ephemeral(self.path)
        try:
            self._check_key()  # first: someone without the key learns nothing, not even which paths exist
            if is_hosted(self.path):  # a symphony session's request: its turn runs here, in this process
                answer = hosted(self.path, self._body())
                self._note(200)
                self._send_json(200, answer)
                return
            app, _, _ = parse_path("POST", self.path)
            arguments = chat_arguments(self._body())
            reply = chat(app=app, ephemeral=self.ephemeral, **arguments)
        except RefusedError as refused:
            self._refuse(refused)
        except MissingAPIKey as error:  # the gateway's own setup is broken, not the request
            self._note(500)
            self._refuse(RefusedError(500, str(error), "server_error"))
        except Exception as error:  # the model call failed; chat() has already recorded it
            status, error_object = error_response(error)
            self._note(status)
            self._send_error(status, error_object)
        else:
            self._note(200)
            self._send_json(200, reply.raw, {"X-Orchestra-Record": reply.id} if reply.id else {})

    def _note(self, status: int):
        """Remember how this call ended, for /health: a 5xx is the gateway (or the model behind
        it) failing at its job, a 200 is it working again. A request the gateway refused (4xx)
        is the caller's mistake and changes nothing. An ephemeral call leaves no trace, so not
        this one either."""
        if self.ephemeral:
            return
        if status >= HTTPStatus.INTERNAL_SERVER_ERROR:  # 5xx: the gateway's job failed
            self.server.failed = status
        elif status < HTTPStatus.BAD_REQUEST:  # under 400: it worked
            self.server.failed = None

    def log_request(self, code="-", size="-"):
        """One line per request (method, path, status; never content), except ephemeral ones:
        those leave no trace at all, not even that they happened. And except monitor-hub's
        two questions, asked every minute: they'd bury the calls."""
        if not self.ephemeral and getattr(self, "path", "") not in ("/health", "/api/tile"):
            super().log_request(code, size)

    def _check_key(self):
        header = self.headers.get("Authorization", "")
        key = header[len("Bearer "):] if header.startswith("Bearer ") else ""
        if not key or not accepts_key(key):
            raise RefusedError(401, "invalid API key: use the model server's key", "authentication_error")

    def _body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise RefusedError(411, "a Content-Length header is required") from None
        if length < 0:
            raise RefusedError(400, "Content-Length can't be negative")
        if length > MAX_BODY:
            raise RefusedError(413, f"the body is over {MAX_BODY:,} bytes")
        try:
            return self.rfile.read(length)
        except TimeoutError:  # the client stopped sending (Handler.timeout): it's the request that failed
            raise RefusedError(408, f"the body didn't arrive within {self.timeout} seconds") from None

    def _refuse(self, refused: RefusedError):
        self._send_error(refused.status, {"message": refused.message, "type": refused.kind})

    def _send_error(self, status: int, error_object: dict):
        """Every error the gateway sends, in the OpenAI shape clients expect: {"error": {...}}."""
        self._send_json(status, {"error": error_object})

    def _send_json(self, status: int, data: dict, headers: dict | None = None):
        self._send(status, json.dumps(data).encode(), "application/json", headers)

    def _send(self, status: int, body: bytes, content_type: str, headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)


class Server(ThreadingHTTPServer):
    """One thread per request. A request still in flight doesn't keep the process alive on exit."""

    daemon_threads = True
    # Connections waiting to be accepted. socketserver's default is 5, so a burst of more than
    # 5 callers at once had connections reset (found by the 8-thread test). oMLX takes 8 at a
    # time; this leaves room for many more waiting.
    request_queue_size = 64
    failed: int | None = None  # the status of the last call, if it failed (5xx) and none has worked since

    def health(self) -> str:
        """What /health answers, in monitor-hub's words: "ok", or "issues: <reason>" when the
        gateway is up but its last call failed. Only a status code: never anything from a call."""
        return f"issues: the last call failed with a {self.failed}" if self.failed else "ok"


def make_server(port: int = DEFAULT_PORT) -> Server:
    """The gateway, listening on 127.0.0.1:`port` (this Mac only), one thread per request.
    Call serve_forever() on it. A missing API key fails here, before it listens, and so
    does a model server URL that is the gateway itself (ValueError)."""
    upstream = urlsplit(str(omlx.client().base_url))
    # Apps reach the gateway by setting *their own* OMLX_BASE_URL to it. If orchestra's own
    # environment (its .env, which textbot and jewels also read) said that, every call would
    # be forwarded back to the gateway, forever.
    if upstream.hostname in ("127.0.0.1", "localhost", "0.0.0.0", "::1") and upstream.port == port:
        raise ValueError(f"the model server's URL ({upstream.geturl()}, from OMLX_BASE_URL) is the gateway's own "
                         "port: set OMLX_BASE_URL only in the apps that should use the gateway")
    return Server(("127.0.0.1", port), Handler)
