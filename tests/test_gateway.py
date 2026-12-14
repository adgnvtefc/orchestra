"""interfaces/gateway.py: the chat layer over HTTP. Each test runs a real gateway on a free
port against a scripted model (no model server), and talks to it over HTTP."""

import http.client
import json
import threading
import urllib.error
import urllib.request

import httpx2
import openai
import pytest

from orchestra import records
from orchestra.interfaces import gateway
from tests.fakes import INCOMPLETE_TOOL_CALL, FakeClient, call, failed, reply, use_model
from tests.test_claude_cli import asks, claude, gets, result, script, started  # noqa: F401 (claude is a fixture)
from tests.test_records import read_log

KEY = FakeClient.api_key
MESSAGES = [{"role": "user", "content": "6 times 7?"}]
BODY = {"model": "m", "messages": MESSAGES}
PATH = "/textbot/v1/chat/completions"


@pytest.fixture
def serve(monkeypatch):
    """serve(replies) starts a gateway whose model answers with `replies`; returns (base URL, the fake)."""
    servers = []

    def start(replies=()):
        fake = use_model(monkeypatch, FakeClient(replies))
        server = gateway.make_server(port=0)  # 0: any free port
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()  # quick shutdown
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}", fake

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def health(url):
    """What the gateway's /health says. It must answer 200 either way."""
    with urllib.request.urlopen(url + "/health", timeout=10) as response:
        assert response.status == 200
        return response.read().decode()


def post(url, path=PATH, body=BODY, key=KEY, raw=None):
    """POST to the gateway; returns (status, headers, parsed JSON body)."""
    data = raw if raw is not None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url + path, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.headers, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, error.headers, json.load(error)


def get(url, path, key=KEY):
    """GET from the gateway; returns (status, parsed JSON body)."""
    request = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


class TestHealth:
    def test_ok(self, serve):
        url, _ = serve()
        assert health(url) == "ok"

    def test_issues_after_a_call_fails_until_one_works(self, serve):
        request = httpx2.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
        url, _ = serve([openai.APIConnectionError(request=request), reply("42")])
        assert post(url)[0] == 502
        assert health(url) == "issues: the last call failed with a 502"  # still a 200: it's up, its job is failing
        assert post(url)[0] == 200
        assert health(url) == "ok"

    def test_a_refused_request_is_the_callers_mistake_not_an_issue(self, serve):
        request = httpx2.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
        url, _ = serve([openai.APIConnectionError(request=request)])
        post(url)
        assert post(url, body={"model": "m"})[0] == 400  # refused before any call: says nothing about the gateway
        assert health(url) == "issues: the last call failed with a 502"
        assert post(url, key="wrong")[0] == 401
        assert health(url) == "issues: the last call failed with a 502"

    def test_an_ephemeral_call_leaves_no_trace_here_either(self, serve):
        request = httpx2.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
        url, _ = serve([openai.APIConnectionError(request=request), openai.APIConnectionError(request=request), reply("42")])
        ephemeral = "/textbot/ephemeral/v1/chat/completions"
        assert post(url, path=ephemeral)[0] == 502
        assert health(url) == "ok"  # its failure isn't remembered
        post(url)
        assert post(url, path=ephemeral)[0] == 200
        assert health(url) == "issues: the last call failed with a 502"  # nor does its success clear one

    def test_the_gateways_own_key_missing_is_an_issue(self, serve, monkeypatch):
        url, _ = serve()

        def missing(key):
            raise gateway.MissingAPIKey("OMLX_API_KEY is not set")

        monkeypatch.setattr(gateway, "accepts_key", missing)
        assert post(url)[0] == 500
        assert health(url) == "issues: the last call failed with a 500"

    def test_needs_no_key_and_calls_no_model(self, serve):
        url, fake = serve()
        urllib.request.urlopen(url + "/health", timeout=10)
        assert fake.requests == []

    @pytest.mark.parametrize("path", ["/textbot/v1/files", "/textbot/v1/chat/completions", "/"])
    def test_other_gets_are_not_found(self, serve, path):
        url, _ = serve()
        assert get(url, path)[0] == 404


class TestTile:
    """GET /api/tile: today's numbers as JSON, for monitor-hub."""

    def test_needs_no_key_and_holds_nothing_a_call_said(self, serve, orchestra_dir):
        url, _ = serve([reply("forty-two")])
        post(url)
        with urllib.request.urlopen(url + "/api/tile", timeout=10) as response:
            assert (response.status, response.headers["Content-Type"]) == (200, "application/json")
            text = response.read().decode()
        tile = json.loads(text)
        assert (tile["calls"], [app["name"] for app in tile["apps"]], tile["latest"]["app"]) == (1, ["textbot"], "textbot")
        assert tile == records.day_summary()
        assert "6 times 7" not in text and "forty-two" not in text

    def test_a_damaged_log_is_an_error_not_a_wrong_number(self, serve, orchestra_dir):
        url, _ = serve([reply("42")])
        post(url)
        log = next((orchestra_dir / "textbot" / "log").glob("*.jsonl"))
        log.write_text(log.read_text() + '{"half\n')
        with pytest.raises(urllib.error.HTTPError) as failed_request:
            urllib.request.urlopen(url + "/api/tile", timeout=10)
        assert failed_request.value.code == 500 and b": not a record" in failed_request.value.read()

    def test_monitor_hubs_questions_arent_logged(self, serve, capfd):
        url, _ = serve([reply("42")])
        health(url)
        urllib.request.urlopen(url + "/api/tile", timeout=10).read()
        post(url)
        log = capfd.readouterr().err
        assert "POST /textbot/v1/chat/completions" in log
        assert "/health" not in log and "/api/tile" not in log


class TestChat:
    def test_answers_with_the_servers_response_unchanged(self, serve):
        response = reply("42", reasoning="6*7 is 42",
                         usage={"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11})
        url, _ = serve([response])
        status, _, body = post(url)
        assert status == 200
        assert body == response.model_dump(exclude_unset=True)  # reasoning_content and all

    def test_recorded_under_the_app_in_the_path(self, serve, orchestra_dir):
        url, _ = serve([reply("42")])
        _, headers, _ = post(url)
        (record,) = read_log(orchestra_dir, "textbot")
        assert record["request"] == BODY
        assert record["response"]["content"] == "42"
        assert headers["X-Orchestra-Record"] == record["id"]  # how the app links its own logs to it

    def test_sends_the_options_as_given(self, serve):
        tools = [{"type": "function", "function": {"name": "bash"}}]
        url, fake = serve([reply(tool_calls=[call("bash", {"command": "ls"})])])
        post(url, body={**BODY, "temperature": 0.2, "max_tokens": 64, "tools": tools, "stream": False})
        assert fake.requests == [{**BODY, "temperature": 0.2, "max_tokens": 64, "tools": tools}]

    def test_metadata_is_recorded_not_sent(self, serve, orchestra_dir):
        url, fake = serve([reply("42")])
        post(url, body={**BODY, "metadata": {"contact": "c1"}})
        assert "metadata" not in fake.requests[0]
        assert read_log(orchestra_dir, "textbot")[0]["metadata"] == {"contact": "c1"}

    def test_an_openai_client_works_with_only_a_base_url(self, serve):
        url, _ = serve([reply("42", reasoning="thinking")])
        client = openai.OpenAI(base_url=url + "/textbot/v1", api_key=KEY, max_retries=0)
        answer = client.chat.completions.create(model="m", messages=MESSAGES)
        assert answer.choices[0].message.content == "42"
        assert answer.choices[0].message.reasoning_content == "thinking"

    def test_a_burst_of_callers_at_once(self, serve, orchestra_dir):
        # 32 at once: with socketserver's default backlog of 5, some of these were reset
        callers = 32
        url, _ = serve([reply(str(n)) for n in range(callers)])
        statuses = []
        threads = [threading.Thread(target=lambda: statuses.append(post(url)[0])) for _ in range(callers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert statuses == [200] * callers
        assert sorted(int(r["response"]["content"]) for r in read_log(orchestra_dir, "textbot")) == list(range(callers))


class TestRefused:
    """Refused before any model call: the model isn't called and nothing is recorded."""

    @pytest.mark.parametrize("key", [None, "", "wrong-key", "test-key-and-more"])
    def test_without_the_servers_key(self, serve, orchestra_dir, key):
        url, fake = serve()
        status, _, body = post(url, key=key)
        assert (status, body["error"]["type"]) == (401, "authentication_error")
        assert fake.requests == [] and not orchestra_dir.exists()

    def test_another_auth_scheme(self, serve):
        url, _ = serve()
        request = urllib.request.Request(url + PATH, data=b"{}", method="POST", headers={"Authorization": f"Basic {KEY}"})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=10)
        assert error.value.code == 401

    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/textbot/v1/completions", "/textbot/chat/completions",
                                      "/a/b/v1/chat/completions", "/sessions/v1/chat/completions"])
    def test_not_an_app_path(self, serve, orchestra_dir, path):
        url, fake = serve()
        status, _, body = post(url, path=path)
        assert (status, body["error"]["type"]) == (404, "not_found")
        assert fake.requests == [] and not orchestra_dir.exists()

    def test_a_query_string_is_ignored(self, serve):
        url, _ = serve([reply("42")])
        assert post(url, path=PATH + "?x=1")[0] == 200

    @pytest.mark.parametrize("raw, message", [
        (b"{not json", "isn't valid JSON"),
        (b"[1, 2]", "must be a JSON object"),
        (json.dumps({**BODY, "top_p": 0.9, "n": 2}).encode(), "unsupported: n, top_p"),
        (json.dumps({**BODY, "stream": True}).encode(), "streaming isn't supported"),
        (json.dumps({"model": "m"}).encode(), "missing: messages"),
        (json.dumps({"model": 7, "messages": MESSAGES}).encode(), "model must be a string"),
        (json.dumps({"model": "m", "messages": "hi"}).encode(), "messages a list"),
        (json.dumps({**BODY, "metadata": ["x"]}).encode(), "metadata must be an object"),
    ])
    def test_not_a_request_the_gateway_can_make_faithfully(self, serve, orchestra_dir, raw, message):
        url, fake = serve()
        status, _, body = post(url, raw=raw)
        assert status == 400 and message in body["error"]["message"]
        assert fake.requests == [] and not orchestra_dir.exists()

    def test_the_unsupported_message_lists_what_is_accepted(self, serve):
        url, _ = serve()
        _, _, body = post(url, body={**BODY, "top_p": 1})
        assert "accepts model, messages, temperature, max_tokens, tools, metadata, stream" in body["error"]["message"]

    def test_no_content_length(self, serve):
        url, _ = serve()
        connection = http.client.HTTPConnection(url.removeprefix("http://"), timeout=10)
        connection.putrequest("POST", PATH)
        connection.putheader("Authorization", f"Bearer {KEY}")
        connection.endheaders()
        assert connection.getresponse().status == 411

    def test_a_negative_length(self, serve):
        url, fake = serve()
        connection = http.client.HTTPConnection(url.removeprefix("http://"), timeout=10)
        connection.putrequest("POST", PATH)
        connection.putheader("Authorization", f"Bearer {KEY}")
        connection.putheader("Content-Length", "-1")
        connection.endheaders()
        assert connection.getresponse().status == 400  # before this, read(-1) waited for the client to hang up
        assert fake.requests == []

    def test_a_body_that_never_arrives_frees_its_thread(self, serve, monkeypatch):
        import socket
        monkeypatch.setattr(gateway.Handler, "timeout", 0.3)
        url, fake = serve()
        host, port = url.removeprefix("http://").split(":")
        with socket.create_connection((host, int(port)), timeout=5) as sock:
            sock.sendall(f"POST {PATH} HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\nContent-Length: 100\r\n\r\n{{}}".encode())
            answer = b""  # the gateway stops waiting for the missing 98 bytes, answers, and closes
            while chunk := sock.recv(1024):  # until it closes: one read may hold the headers only
                answer += chunk
        assert answer.startswith(b"HTTP/1.0 408") and b"didn't arrive within 0.3 seconds" in answer
        assert fake.requests == []

    def test_too_large(self, serve, monkeypatch):
        monkeypatch.setattr(gateway, "MAX_BODY", 10)
        url, _ = serve()
        assert post(url)[0] == 413

    def test_the_gateways_own_key_missing(self, serve, monkeypatch):
        url, _ = serve()

        def missing(key):
            raise gateway.MissingAPIKey("OMLX_API_KEY is not set")

        monkeypatch.setattr(gateway, "accepts_key", missing)
        status, _, body = post(url)
        assert (status, body["error"]["message"]) == (500, "OMLX_API_KEY is not set")


class TestModelServerFails:
    """The call was made and failed: chat() recorded it; the caller gets the server's error."""

    def test_the_servers_refusal_is_passed_on(self, serve, orchestra_dir):
        request = httpx2.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
        error = openai.BadRequestError("bad", response=httpx2.Response(400, request=request),
                                       body={"message": "model not loaded", "type": "invalid_request_error"})
        url, _ = serve([error])
        status, _, body = post(url)
        assert (status, body) == (400, {"error": {"message": "model not loaded", "type": "invalid_request_error"}})
        assert read_log(orchestra_dir, "textbot")[0]["error"].startswith("BadRequestError")

    def test_a_late_failure_in_a_200_is_a_500_with_the_servers_error(self, serve, orchestra_dir):
        # a client like chaos then gets the server's real reason, not a body without choices
        url, _ = serve([failed(INCOMPLETE_TOOL_CALL)])
        status, _, body = post(url)
        assert (status, body) == (500, {"error": INCOMPLETE_TOOL_CALL})
        assert "incomplete_tool_call" in read_log(orchestra_dir, "textbot")[0]["error"]

    def test_an_unreachable_server_is_a_bad_gateway(self, serve, orchestra_dir):
        request = httpx2.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
        url, _ = serve([openai.APIConnectionError(request=request)])
        assert post(url)[0] == 502
        assert read_log(orchestra_dir, "textbot")[0]["error"].startswith("APIConnectionError")


class TestMakeServer:
    def test_a_missing_key_fails_before_listening(self, monkeypatch):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        with pytest.raises(gateway.MissingAPIKey):
            gateway.make_server(port=0)

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "0.0.0.0", "[::1]"])
    def test_refuses_a_model_server_url_that_is_itself(self, monkeypatch, host):
        fake = use_model(monkeypatch, FakeClient([]))
        fake.base_url = f"http://{host}:8123/v1"
        with pytest.raises(ValueError, match="is the gateway's own port"):
            gateway.make_server(port=8123)

    def test_listens_only_on_this_mac(self, monkeypatch):
        use_model(monkeypatch, FakeClient([]))
        server = gateway.make_server(port=0)
        try:
            assert server.server_address[0] == "127.0.0.1"
        finally:
            server.server_close()


class TestEphemeral:
    EPHEMERAL = "/textbot/ephemeral/v1/chat/completions"

    def test_answers_and_leaves_no_record(self, serve, orchestra_dir):
        response = reply("42", reasoning="6*7")
        url, _ = serve([response])
        status, headers, body = post(url, path=self.EPHEMERAL, body={**BODY, "metadata": {"contact": "c1"}})
        assert (status, body) == (200, response.model_dump(exclude_unset=True))
        assert "X-Orchestra-Record" not in headers
        assert not orchestra_dir.exists()

    def test_not_even_a_log_line(self, serve, capfd):
        url, _ = serve([reply("1"), reply("2")])
        post(url, path=self.EPHEMERAL)
        post(url)  # an ordinary call, for comparison
        log = capfd.readouterr().err
        assert "POST /textbot/v1/chat/completions" in log
        assert "ephemeral" not in log

    def test_a_failure_is_passed_on_and_not_recorded(self, serve, orchestra_dir):
        request = httpx2.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
        url, _ = serve([openai.APIConnectionError(request=request)])
        assert post(url, path=self.EPHEMERAL)[0] == 502
        assert not orchestra_dir.exists()

    def test_still_needs_the_key_and_a_refusal_is_not_logged_either(self, serve, capfd):
        url, fake = serve()
        assert post(url, path=self.EPHEMERAL, key="wrong")[0] == 401
        assert fake.requests == []
        assert "ephemeral" not in capfd.readouterr().err

    def test_an_app_called_ephemeral_is_just_an_app(self, serve, orchestra_dir):
        url, _ = serve([reply("42")])
        assert post(url, path="/ephemeral/v1/chat/completions")[0] == 200
        assert len(read_log(orchestra_dir, "ephemeral")) == 1


class TestModels:
    """GET /<app>/v1/models: the model server's list, passed on. Not a model call, so not recorded."""

    def test_the_servers_list_unchanged(self, serve, orchestra_dir):
        url, fake = serve()
        status, body = get(url, "/textbot/v1/models")
        assert (status, body) == (200, fake.models.list().model_dump(exclude_unset=True))
        assert [m["id"] for m in body["data"]] == ["fake-model"]
        assert not orchestra_dir.exists()

    def test_an_openai_client_can_list_them(self, serve):
        # what chaos does before every night: client.models.list()
        url, _ = serve()
        client = openai.OpenAI(base_url=url + "/chaos/v1", api_key=KEY, max_retries=0)
        assert [m.id for m in client.models.list().data] == ["fake-model"]

    def test_on_the_ephemeral_path_too_and_unlogged(self, serve, capfd):
        url, _ = serve()
        assert get(url, "/textbot/ephemeral/v1/models")[0] == 200
        assert "models" not in capfd.readouterr().err

    def test_needs_the_key(self, serve):
        url, _ = serve()
        assert get(url, "/textbot/v1/models", key=None)[0] == 401
        assert get(url, "/textbot/v1/models", key="wrong")[0] == 401

    def test_post_is_not_found(self, serve):
        url, _ = serve()
        assert post(url, path="/textbot/v1/models")[0] == 404

    def test_an_unreachable_server_is_a_bad_gateway(self, monkeypatch, serve):
        request = httpx2.Request("GET", "http://127.0.0.1:8000/v1/models")
        url, fake = serve()
        fake.models._names = openai.APIConnectionError(request=request)
        status, body = get(url, "/textbot/v1/models")
        assert (status, body["error"]["type"]) == (502, "connection_error")

    def test_the_gateways_own_key_missing(self, serve, monkeypatch):
        url, _ = serve()

        def missing(key):
            raise gateway.MissingAPIKey("OMLX_API_KEY is not set")

        monkeypatch.setattr(gateway, "accepts_key", missing)
        assert get(url, "/textbot/v1/models")[0] == 500


class TestClaude:
    """A model named "claude:<model>" through the gateway: answered by the `claude` command
    (scripted here), recorded like any call, and returned in the shape an OpenAI client expects."""

    BODY = {"model": "claude:sonnet", "messages": MESSAGES}

    def test_a_call_is_answered_and_recorded(self, serve, claude, orchestra_dir):
        url, fake = serve()
        claude(started(), asks("t1", "WebSearch", query="6 times 7"), gets("t1", "42"), result("42"))
        status, headers, body = post(url, body=self.BODY)
        assert status == 200 and body["object"] == "chat.completion"
        assert body["choices"] == [{"index": 0, "message": {"role": "assistant", "content": "42"}, "finish_reason": "stop"}]
        assert body["model"] == "claude-sonnet-5-5" and body["usage"]["prompt_tokens"] == 140
        (record,) = read_log(orchestra_dir, "textbot")
        assert headers["X-Orchestra-Record"] == record["id"]
        assert record["request"] == self.BODY
        assert record["response"]["ran"] == [{"id": "t1", "tool": "WebSearch", "ran_by": "claude", "input": {"query": "6 times 7"}, "result": "42", "failed": False}]
        assert fake.requests == []  # the local model was never asked

    def test_an_openai_client_reads_the_answer(self, serve, claude):
        url, _ = serve()
        client = openai.OpenAI(base_url=url + "/textbot/v1", api_key=KEY, max_retries=0)
        answer = client.chat.completions.create(model="claude:sonnet", messages=MESSAGES)
        assert answer.choices[0].message.content == "4" and answer.choices[0].finish_reason == "stop"
        assert answer.usage.total_tokens == 145

    def test_what_claude_cant_take_is_a_400_and_recorded(self, serve, claude, orchestra_dir):
        url, _ = serve()
        status, _, body = post(url, body={**self.BODY, "temperature": 0.2})
        assert status == 400 and body["error"]["type"] == "invalid_request_error"
        assert "`temperature`" in body["error"]["message"]
        (record,) = read_log(orchestra_dir, "textbot")
        assert record["error"].startswith("NotSupported:")
        assert claude.calls == []

    def test_tools_are_a_400_over_http(self, serve, claude):
        # Claude calls tools during the call, and an HTTP caller's tools can't be run from here.
        url, _ = serve()
        status, _, body = post(url, body={**self.BODY, "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}]})
        assert status == 400 and "only from a caller that runs them" in body["error"]["message"]
        assert claude.calls == []

    def test_the_command_failing_is_a_502(self, serve, claude):
        url, _ = serve()
        claude(started(), result("Failed to authenticate: run `claude auth login`", is_error=True))
        status, _, body = post(url, body=self.BODY)
        assert status == 502 and body["error"] == {"message": "Failed to authenticate: run `claude auth login`", "type": "claude_error"}

    def test_the_gateway_still_asks_for_the_local_servers_key(self, serve, claude):
        url, _ = serve()
        assert post(url, body=self.BODY, key="wrong")[0] == 401
        assert claude.calls == []

    def test_ephemeral_keeps_nothing(self, serve, claude, orchestra_dir):
        url, _ = serve()
        status, headers, body = post(url, path="/textbot/ephemeral/v1/chat/completions", body=self.BODY)
        assert status == 200 and body["choices"][0]["message"]["content"] == "4"
        assert "X-Orchestra-Record" not in headers and not orchestra_dir.exists()

    def test_the_model_list_adds_claudes_when_the_command_is_installed(self, serve, tmp_path, monkeypatch):
        url, _ = serve()
        script(tmp_path, monkeypatch, "exit 0\n")
        status, body = get(url, "/textbot/v1/models")
        assert status == 200 and body["object"] == "list"
        assert [m["id"] for m in body["data"]] == ["fake-model", "claude:haiku", "claude:sonnet", "claude:opus", "claude:fable"]
        assert body["data"][1] == {"id": "claude:haiku", "object": "model", "owned_by": "anthropic"}
        client = openai.OpenAI(base_url=url + "/chaos/v1", api_key=KEY, max_retries=0)
        assert "claude:sonnet" in [m.id for m in client.models.list().data]

    def test_the_model_list_leaves_them_out_when_it_isnt(self, serve):
        url, _ = serve()  # conftest: no command
        assert [m["id"] for m in get(url, "/textbot/v1/models")[1]["data"]] == ["fake-model"]
