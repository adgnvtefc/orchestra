"""A tool server: how the `claude` command reaches tools that orchestra runs.

With the local model, the model asks for a tool and the caller runs it. The `claude` command
runs its own loop instead, so it can't hand a tool call back. What it can do is load tools
from a small server and call them itself. ToolServer is that server, alive for one call:

    with ToolServer(tools, run) as server:
        ...start the command, pointed at server.config()...

    tools   what to offer: the same function schemas a local model is sent
            ([{"type": "function", "function": {"name", "description", "parameters"}}])
    run     runs one call and returns its result as text. It's given the call in the shape
            the local model sends one ({"id", "type": "function", "function": {"name",
            "arguments"}}, arguments a JSON string), so the same code can run either's

It listens on this Mac only (127.0.0.1), on a port picked when it starts, and answers only
requests that carry its secret: another program on this Mac that finds the port can't call
the tools. One call runs at a time, though the command may ask for two at once.

The command speaks MCP (Model Context Protocol) to such a server: JSON-RPC messages, each a
POST with a JSON body. Three matter here:

    initialize    -> who the server is
    tools/list    -> the tools on offer: [{"name", "description", "inputSchema"}]
    tools/call    {"name", "arguments"} -> {"content": [{"type": "text", "text": "..."}], "isError": false}

A message without an "id" is a notification: nothing is sent back but "accepted".
"""

import hmac
import json
import secrets
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NAME = "orchestra"  # the server's name: the command calls its tools "mcp__orchestra__<tool>"
PREFIX = f"mcp__{NAME}__"
# Claude Code's id for a tool call, sent with tools/call: the same id its printed events use
_CALL_ID = "claudecode/toolUseId"


class ToolServer:
    """Offers `tools` to one run of the `claude` command, and runs each call with `run`."""

    def __init__(self, tools: list[dict], run: Callable[[dict], str]):
        self.tools, self.run = tools, run
        self.secret = secrets.token_urlsafe(32)
        self._one_at_a_time = threading.Lock()
        self._http = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)  # 0: any free port
        self._http.daemon_threads = True
        self._http.tool_server = self  # how a request's handler finds this object

    def __enter__(self) -> "ToolServer":
        threading.Thread(target=self._http.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return self

    def __exit__(self, *error) -> None:
        self._http.shutdown()
        self._http.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._http.server_address[1]}/mcp"

    @property
    def names(self) -> list[str]:
        """Each tool's name as the command knows it: "mcp__orchestra__read_file"."""
        return [PREFIX + tool["function"]["name"] for tool in self.tools]

    def config(self) -> dict:
        """What the command is given (--mcp-config) to find this server. It holds the secret,
        so it goes in a file only this user can read, never on the command line."""
        return {"mcpServers": {NAME: {"type": "http", "url": self.url, "headers": {"Authorization": f"Bearer {self.secret}"}}}}

    def answer(self, message: dict) -> dict | None:
        """One JSON-RPC message in, its reply out (None for a notification)."""
        method, request_id = message.get("method"), message.get("id")
        if request_id is None:
            return None
        if method == "initialize":
            result = {"protocolVersion": message.get("params", {}).get("protocolVersion"),
                      "capabilities": {"tools": {}}, "serverInfo": {"name": NAME, "version": "1"}}
        elif method == "tools/list":
            result = {"tools": [{"name": tool["function"]["name"], "description": tool["function"].get("description", ""),
                                 "inputSchema": tool["function"].get("parameters") or {"type": "object", "properties": {}}}
                                for tool in self.tools]}
        elif method == "tools/call":
            result = self._call(message.get("params", {}))
        else:  # the command also probes for things this server doesn't have
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": f"no such method: {method}"}}
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _call(self, params: dict) -> dict:
        call = {"id": params.get("_meta", {}).get(_CALL_ID) or f"call_{secrets.token_hex(6)}", "type": "function",
                "function": {"name": params.get("name"), "arguments": json.dumps(params.get("arguments") or {})}}
        with self._one_at_a_time:
            try:
                return {"content": [{"type": "text", "text": self.run(call)}], "isError": False}
            except Exception as error:  # told to the model, like any tool failure: the call goes on
                return {"content": [{"type": "text", "text": f"Error: {type(error).__name__}: {error}"}], "isError": True}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        server: ToolServer = self.server.tool_server
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", "")))
        except ValueError:
            return self._send(411)
        given = self.headers.get("Authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {server.secret}".encode()):  # constant time
            return self._send(401)
        try:
            message = json.loads(body)
        except ValueError:
            return self._send(400)
        if not isinstance(message, dict):
            return self._send(400)
        reply = server.answer(message)
        if reply is None:
            return self._send(202)  # a notification: accepted, nothing to say
        self._send(200, json.dumps(reply).encode())

    def do_GET(self):
        self._send(405)  # the command asks whether the server will push messages to it: it won't

    def _send(self, status: int, body: bytes = b""):
        self.send_response(status)
        if body:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        """Nothing is printed: each tool run is recorded by whoever runs it."""
