"""providers/: reaching the model server. make_client() builds a client, client() is the one
every call uses, and send() makes one call and translates the answer into plain dicts
(calls.chat() records it)."""

import httpx2
from typing import ClassVar
import openai
import pytest

from orchestra.providers import MissingAPIKey, omlx
from tests.fakes import INCOMPLETE_TOOL_CALL, FakeClient, call, failed, reply


@pytest.fixture
def env(monkeypatch):
    """A controlled environment: the real .env is never read, and OMLX_* vars start unset."""
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    monkeypatch.delenv("OMLX_BASE_URL", raising=False)
    return monkeypatch


class TestMakeClient:
    def test_missing_key_is_an_ordinary_exception(self, env):
        # A program using the harness can catch it; SystemExit would have ended that program.
        with pytest.raises(MissingAPIKey, match="OMLX_API_KEY is not set"):
            omlx.make_client()
        assert issubclass(MissingAPIKey, Exception)

    def test_does_not_read_dotenv_files(self, env, tmp_path, monkeypatch):
        # Loading .env is the interface's job; the provider only reads the environment.
        (tmp_path / ".env").write_text("OMLX_API_KEY=from-a-file\n")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(MissingAPIKey):
            omlx.make_client()

    def test_empty_key_counts_as_missing(self, env):
        env.setenv("OMLX_API_KEY", "")
        with pytest.raises(MissingAPIKey):
            omlx.make_client()

    def test_default_base_url(self, env):
        env.setenv("OMLX_API_KEY", "test-key")
        client = omlx.make_client()
        assert str(client.base_url).rstrip("/") == "http://127.0.0.1:8000/v1"
        assert client.api_key == "test-key"

    def test_base_url_from_env(self, env):
        env.setenv("OMLX_API_KEY", "test-key")
        env.setenv("OMLX_BASE_URL", "http://example.test:9999/v1")
        assert str(omlx.make_client().base_url).rstrip("/") == "http://example.test:9999/v1"

    def test_long_timeout_for_local_models(self, env):
        env.setenv("OMLX_API_KEY", "test-key")
        assert omlx.make_client().timeout == 600

    def test_retries_are_set_here_not_left_to_the_sdk(self, env):
        env.setenv("OMLX_API_KEY", "test-key")
        assert omlx.make_client().max_retries == omlx.MAX_RETRIES == 2


class TestClient:
    def test_made_once_then_reused(self, env):
        env.setenv("OMLX_API_KEY", "test-key")
        first = omlx.client()
        assert omlx.client() is first  # one client, so calls share its connections

    def test_a_missing_key_is_not_cached(self, env):
        with pytest.raises(MissingAPIKey):
            omlx.client()
        env.setenv("OMLX_API_KEY", "test-key")  # setting the key later works
        assert omlx.client().api_key == "test-key"

    def test_a_missing_key_fails_before_a_session_exists(self, env, tmp_path, monkeypatch, sessions_dir):
        from orchestra import orchestrator
        (tmp_path / "agents").mkdir()
        (tmp_path / "agents" / "base.md").write_text("---\nmodel: m\ntemperature: 0.1\nmax_steps: 3\n---\nPrompt.\n")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(MissingAPIKey):
            orchestrator.new_conversation("base", app="orchestra-test")
        assert not sessions_dir.exists()


class TestSend:
    REQUEST: ClassVar[dict] = {"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 0.5}

    def send(self, client):
        """send(), with `client` (a scripted FakeClient) as oMLX's client."""
        omlx.client = lambda: client  # the autouse no_model_client fixture puts the real one back afterwards
        return omlx.send(self.REQUEST)

    def test_sends_the_request_exactly_as_given(self):
        client = FakeClient([reply("hi")])
        self.send(client)
        assert client.requests == [self.REQUEST]

    def test_answer_as_a_plain_dict(self):
        usage = {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25, "prompt_tokens_details": {"cached_tokens": 12}}
        answer = self.send(FakeClient([reply("42", reasoning="6*7", usage=usage)]))
        assert answer == {
            "content": "42", "reasoning": "6*7", "tool_calls": [], "finish_reason": "stop", "model": "fake-model",
            "usage": {"prompt": 20, "completion": 5, "cached": 12},
            "server_usage": answer["server_usage"], "raw": answer["raw"],
            "ran": [],  # oMLX runs nothing itself: it asks, and orchestra runs
        }
        assert answer["server_usage"]["total_tokens"] == 25  # the server's own block, kept whole

    def test_raw_is_the_response_exactly_as_sent(self):
        response = reply("42", reasoning="6*7")
        raw = self.send(FakeClient([response]))["raw"]
        assert raw == response.model_dump(exclude_unset=True)
        assert raw["choices"][0]["message"]["reasoning_content"] == "6*7"  # oMLX's extra field survives
        assert "usage" not in raw and "service_tier" not in raw  # nothing the server didn't send

    def test_tool_calls_are_plain_dicts(self):
        wanted = call("bash", {"command": "ls"}, call_id="call_1")
        answer = self.send(FakeClient([reply(tool_calls=[wanted])]))
        assert (answer["tool_calls"], answer["finish_reason"]) == ([wanted], "tool_calls")

    def test_no_usage_or_reasoning_reported(self):
        answer = self.send(FakeClient([reply("hi")]))
        assert (answer["usage"], answer["server_usage"], answer["reasoning"]) == (
            {"prompt": 0, "completion": 0, "cached": 0}, None, None)

    def test_usage_without_cache_details(self):
        usage = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
        assert self.send(FakeClient([reply("hi", usage=usage)]))["usage"] == {"prompt": 3, "completion": 1, "cached": 0}

    def test_server_errors_are_raised(self):
        with pytest.raises(ConnectionError):
            self.send(FakeClient([ConnectionError("gone")]))



class TestModels:
    def test_the_servers_list_as_sent(self):
        client = FakeClient([], models=("a", "b"))
        omlx.client = lambda: client  # the autouse no_model_client fixture puts the real one back afterwards
        listed = omlx.models()
        assert listed == client.models.list().model_dump(exclude_unset=True)
        assert (listed["object"], [m["id"] for m in listed["data"]]) == ("list", ["a", "b"])


class TestAcceptsKey:
    def test_only_the_servers_own_key(self, env):
        env.setenv("OMLX_API_KEY", "test-key")
        assert omlx.accepts_key("test-key")
        assert not omlx.accepts_key("test-ke") and not omlx.accepts_key("") and not omlx.accepts_key("test-key ")

    def test_no_servers_key_is_missing_not_false(self, env):
        # a gateway with no key of its own is misconfigured; it must not look like a bad caller
        with pytest.raises(MissingAPIKey):
            omlx.accepts_key("anything")


class TestErrorResponse:
    REQUEST = httpx2.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")

    def status_error(self, status, body):
        response = httpx2.Response(status, request=self.REQUEST)
        return openai.APIStatusError("server said no", response=response, body=body)

    def test_the_servers_status_and_error_object(self):
        error = self.status_error(404, {"message": "no such model", "type": "invalid_request_error"})
        assert omlx.error_response(error) == (404, {"message": "no such model", "type": "invalid_request_error"})

    def test_a_status_error_without_an_object(self):
        assert omlx.error_response(self.status_error(500, "Internal Server Error")) == (
            500, {"message": "server said no", "type": "server_error"})

    def test_timeout_is_gateway_timeout(self):
        status, body = omlx.error_response(openai.APITimeoutError(request=self.REQUEST))
        assert (status, body["type"]) == (504, "timeout")

    def test_unreachable_is_bad_gateway(self):
        status, body = omlx.error_response(openai.APIConnectionError(request=self.REQUEST))
        assert (status, body["type"]) == (502, "connection_error")

    def test_anything_else(self):
        assert omlx.error_response(RuntimeError("boom")) == (500, {"message": "RuntimeError: boom", "type": "server_error"})


class TestServerError:
    """oMLX's late failure: a 200 whose body is only {"error": ...} (reproduced 2026-11-21: a tool
    call cut off by max_tokens). Before this, reading it crashed with a bare TypeError."""

    def send(self, response):
        client = FakeClient([response])
        omlx.client = lambda: client
        return omlx.send({"model": "m", "messages": []})

    def test_raises_the_servers_own_error(self):
        with pytest.raises(omlx.ServerError) as info:
            self.send(failed(INCOMPLETE_TOOL_CALL))
        assert info.value.error == INCOMPLETE_TOOL_CALL
        assert str(info.value) == "Model output contains an unrecoverable tool call. (incomplete_tool_call)"

    def test_no_error_object_either(self):
        with pytest.raises(omlx.ServerError, match="had no choices"):
            self.send(failed())

    def test_passed_on_as_a_500_with_the_servers_error(self):
        assert omlx.error_response(omlx.ServerError(INCOMPLETE_TOOL_CALL)) == (500, INCOMPLETE_TOOL_CALL)
