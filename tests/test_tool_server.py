"""providers/tool_server.py: the small server the `claude` command reaches orchestra's tools
through. Each test talks to a real one over HTTP, the way the command does."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from orchestra.providers.tool_server import ToolServer

READ = {"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
BARE = {"type": "function", "function": {"name": "now"}}  # no description, no parameters


@pytest.fixture
def server():
    calls = []

    def run(call):
        calls.append(call)
        if call["function"]["name"] == "now":
            raise RuntimeError("the clock is broken")
        return f"ran {call['function']['name']} with {call['function']['arguments']}"
    with ToolServer([READ, BARE], run) as started:
        started.calls = calls
        yield started


def post(server, message, secret=None, raw=None, headers=None):
    """POST one message; returns (status, parsed body or None)."""
    headers = {"Authorization": f"Bearer {server.secret if secret is None else secret}", **(headers or {})}
    request = urllib.request.Request(server.url, data=raw if raw is not None else json.dumps(message).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            body = response.read()
            return response.status, json.loads(body) if body else None
    except urllib.error.HTTPError as error:
        return error.code, None


def ask(server, method, params=None, request_id=1):
    return post(server, {"jsonrpc": "2.0", "id": request_id, "method": method, **({"params": params} if params is not None else {})})


class TestProtocol:
    def test_initialize_says_who_it_is_in_the_version_it_was_asked_in(self, server):
        status, reply = ask(server, "initialize", {"protocolVersion": "2025-11-25", "capabilities": {}})
        assert status == 200 and reply == {"jsonrpc": "2.0", "id": 1, "result": {
            "protocolVersion": "2025-11-25", "capabilities": {"tools": {}}, "serverInfo": {"name": "orchestra", "version": "1"}}}

    def test_the_tools_on_offer(self, server):
        _, reply = ask(server, "tools/list")
        assert reply["result"]["tools"] == [
            {"name": "read_file", "description": "Read a file.", "inputSchema": READ["function"]["parameters"]},
            {"name": "now", "description": "", "inputSchema": {"type": "object", "properties": {}}}]

    def test_a_call_runs_the_callers_function_with_a_call_shaped_like_a_local_models(self, server):
        _, reply = ask(server, "tools/call", {"name": "read_file", "arguments": {"path": "a.txt"}, "_meta": {"claudecode/toolUseId": "toolu_9"}})
        assert reply["result"] == {"content": [{"type": "text", "text": 'ran read_file with {"path": "a.txt"}'}], "isError": False}
        assert server.calls == [{"id": "toolu_9", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}]

    def test_a_call_without_claudes_id_or_arguments_still_runs(self, server):
        _, reply = ask(server, "tools/call", {"name": "read_file"})
        assert reply["result"]["isError"] is False
        (call,) = server.calls
        assert call["id"].startswith("call_") and call["function"]["arguments"] == "{}"

    def test_the_function_raising_is_told_to_the_model_not_raised(self, server):
        _, reply = ask(server, "tools/call", {"name": "now", "arguments": {}})
        assert reply["result"] == {"content": [{"type": "text", "text": "Error: RuntimeError: the clock is broken"}], "isError": True}

    def test_a_notification_is_accepted_and_not_answered(self, server):
        assert post(server, {"jsonrpc": "2.0", "method": "notifications/initialized"}) == (202, None)

    def test_a_method_it_doesnt_have(self, server):
        _, reply = ask(server, "server/discover", request_id="probe")
        assert reply == {"jsonrpc": "2.0", "id": "probe", "error": {"code": -32601, "message": "no such method: server/discover"}}

    def test_get_is_not_allowed(self, server):
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(server.url, timeout=10)
        assert refused.value.code == 405


class TestKeptToItself:
    def test_it_listens_on_this_mac_only(self, server):
        assert server.url.startswith("http://127.0.0.1:") and server.url.endswith("/mcp")

    @pytest.mark.parametrize("secret", ["", "wrong", "x" * 43])
    def test_without_its_secret_nothing_runs(self, server, secret):
        assert post(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_file"}}, secret=secret) == (401, None)
        assert server.calls == []

    def test_each_server_has_its_own_secret(self, server):
        with ToolServer([], lambda call: "") as other:
            assert other.secret != server.secret and len(server.secret) >= 32

    def test_the_config_points_at_it_and_holds_the_secret(self, server):
        assert server.config() == {"mcpServers": {"orchestra": {
            "type": "http", "url": server.url, "headers": {"Authorization": f"Bearer {server.secret}"}}}}
        assert server.names == ["mcp__orchestra__read_file", "mcp__orchestra__now"]

    @pytest.mark.parametrize("raw", [b"not json", b"[1, 2]"])
    def test_a_body_that_isnt_a_message(self, server, raw):
        assert post(server, None, raw=raw) == (400, None)

    def test_a_request_without_a_length(self, server):
        import http.client
        connection = http.client.HTTPConnection(*server.url.removeprefix("http://").removesuffix("/mcp").split(":"), timeout=10)
        connection.putrequest("POST", "/mcp")
        connection.putheader("Authorization", f"Bearer {server.secret}")
        connection.endheaders()
        assert connection.getresponse().status == 411
        connection.close()

    def test_it_stops_when_the_call_is_over(self):
        with ToolServer([], lambda call: "") as gone:
            url = gone.url
        with pytest.raises(urllib.error.URLError):
            urllib.request.urlopen(url, timeout=2)


class TestOneAtATime:
    def test_two_calls_at_once_run_one_after_the_other(self):
        running, most = [], []
        lock = threading.Lock()

        def run(call):
            with lock:
                running.append(call["id"])
                most.append(len(running))
            threading.Event().wait(0.05)
            with lock:
                running.remove(call["id"])
            return "done"
        with ToolServer([READ], run) as server:
            threads = [threading.Thread(target=ask, args=(server, "tools/call", {"name": "read_file", "arguments": {}}, n)) for n in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        assert max(most) == 1 and len(most) == 4
