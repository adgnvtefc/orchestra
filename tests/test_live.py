"""Live tests against a real model on oMLX. Opt-in and slow: `uv run pytest -m live`.

These are the Phase 1 acceptance tests, automated. Model output varies run to run,
so they check outcomes (files on disk, facts in the answer), never exact wording.
"""

import os
import urllib.request

import pytest
from dotenv import load_dotenv

from orchestra import orchestrator
from orchestra.policy import approve_all

pytestmark = pytest.mark.live



@pytest.fixture(scope="module", autouse=True)
def require_server():
    load_dotenv()
    if not os.environ.get("OMLX_API_KEY"):
        pytest.skip("OMLX_API_KEY not set")
    base = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000/v1")
    try:
        urllib.request.urlopen(base + "/models", timeout=3)
    except urllib.error.HTTPError:
        pass  # 401 etc.: the server is up
    except OSError:
        pytest.skip(f"no model server at {base}")


def test_lists_empty_workspace():
    # environment="none": base's python-dev environment would put .venv/ and .orchestra/ in the
    # workspace, and an agent that runs `ls -la` would rightly say it isn't empty.
    answer = orchestrator.run("What files are in the workspace? Answer briefly.", app="orchestra-test", approver=approve_all, environment="none")
    assert "empty" in answer.lower() or "no files" in answer.lower(), f"model's answer: {answer!r}"


def test_writes_and_runs_a_script(sessions_dir):
    answer = orchestrator.run("Write primes.py that prints the first 10 primes, run it, and tell me the output", app="orchestra-test", approver=approve_all)
    (session,) = [p for p in sessions_dir.iterdir() if p.is_dir()]
    assert (session / "workspace" / "primes.py").is_file()
    assert "29" in answer  # the 10th prime


def test_recovers_from_missing_file():
    answer = orchestrator.run("Read notes.txt and summarize it", app="orchestra-test", approver=approve_all)
    # The model may word it many ways; what matters is it reports the file as missing, not invented.
    missing = ("not found", "doesn't exist", "does not exist", "couldn't find", "could not find",
               "no such", "isn't", "is not", "wasn't", "no file", "not exist", "missing", "empty")
    assert any(phrase in answer.lower() for phrase in missing), f"model's answer: {answer!r}"


def test_chat_records_a_real_call(orchestra_dir):
    from orchestra import chat
    from orchestra.config import load_agent_config
    from tests.test_records import read_log

    model = load_agent_config("agents/base.md")["model"]
    result = chat(app="orchestra-test", model=model, metadata={"why": "live test"},
                  messages=[{"role": "user", "content": "What is 6 times 7? Just the number."}])
    assert "42" in result.content
    (record,) = read_log(orchestra_dir, "orchestra-test")
    assert record["response"]["content"] == result.content
    assert record["usage"]["completion"] > 0


def test_gateway_records_a_real_call(orchestra_dir):
    import threading
    import openai
    from orchestra.config import load_agent_config
    from orchestra.interfaces import gateway
    from tests.test_records import read_log

    server = gateway.make_server(port=0)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        client = openai.OpenAI(base_url=f"http://127.0.0.1:{server.server_address[1]}/orchestra-test/v1",
                               api_key=os.environ["OMLX_API_KEY"], max_retries=0)
        answer = client.chat.completions.with_raw_response.create(
            model=load_agent_config("agents/base.md")["model"],
            messages=[{"role": "user", "content": "What is 6 times 7? Just the number."}])
    finally:
        server.shutdown()
        server.server_close()
    assert "42" in answer.parse().choices[0].message.content
    (record,) = read_log(orchestra_dir, "orchestra-test")
    assert answer.headers["X-Orchestra-Record"] == record["id"]
    assert record["response"]["reasoning"]  # oMLX's reasoning, passed through and recorded
