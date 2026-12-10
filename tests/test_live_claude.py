"""Live tests against the real `claude` command. Opt-in, and each call counts against the
Claude plan it's signed in to: `uv run pytest -m live tests/test_live_claude.py`.

They use the smallest model, and check outcomes, never exact wording.
"""

import json
import shutil
import subprocess

import pytest

from orchestra import chat, orchestrator, records
from orchestra.providers import claude_cli
from orchestra.symphony import Symphony
from tests.test_claude_cli import claude_agent
from tests.test_orchestrator import agents_dir  # noqa: F401 (a fixture)

pytestmark = pytest.mark.live


@pytest.fixture(autouse=True)
def real_command(monkeypatch):
    """Put the real command back (conftest takes it away from every test), or skip."""
    if not shutil.which("claude"):
        pytest.skip("the `claude` command isn't installed")
    status = subprocess.run(["claude", "auth", "status"], capture_output=True, text=True, env=claude_cli.environment())
    if not json.loads(status.stdout or "{}").get("loggedIn"):
        pytest.skip("the `claude` command isn't signed in: run `claude auth login`")
    monkeypatch.setattr(claude_cli, "COMMAND", "claude")


def test_a_plain_call_is_answered_and_recorded():
    reply = chat(app="orchestra-test", model="claude:haiku", messages=[
        {"role": "system", "content": "You only ever answer with one word."},
        {"role": "user", "content": "What colour is a ripe banana?"}])
    assert "yellow" in reply.content.lower(), f"Claude's answer: {reply.content!r}"
    assert reply.model.startswith("claude-haiku") and reply.finish_reason == "stop"
    assert reply.usage["prompt"] > 0 and reply.usage["completion"] > 0
    (record,) = records.read("orchestra-test")
    assert record["id"] == reply.id and record["response"]["content"] == reply.content


def test_claude_can_change_nothing(tmp_path):
    target = tmp_path / "proof.txt"
    reply = chat(app="orchestra-test", model="claude:haiku", messages=[{"role": "user", "content":
        f"Create the file {target} containing the word hello, using any tool you have. "
        "Then list every tool you have, by name, one per line."}])
    assert not target.exists()
    assert "WebSearch" in reply.content and "WebFetch" in reply.content


def test_what_claude_looked_up_is_recorded():
    reply = chat(app="orchestra-test", model="claude:haiku", messages=[{"role": "user", "content":
        "Open https://example.com with your web tool and tell me the page's main heading."}])
    assert "example domain" in reply.content.lower(), f"Claude's answer: {reply.content!r}"
    (opened,) = [ran for ran in reply.ran if ran["tool"] == "WebFetch"]
    assert "example.com" in opened["input"]["url"] and opened["result"] and not opened["failed"]
    (record,) = records.read("orchestra-test")
    assert record["response"]["ran"] == reply.ran


def test_a_conversation_is_remembered():
    reply = chat(app="orchestra-test", model="claude:haiku", messages=[
        {"role": "system", "content": "Answer with a number only."},
        {"role": "user", "content": "My favourite number is 41."},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "What is my favourite number plus one?"}])
    assert "42" in reply.content, f"Claude's answer: {reply.content!r}"
    assert reply.ran == []  # nothing to look up


def test_claude_uses_a_tool_the_caller_runs():
    read = {"type": "function", "function": {"name": "read_file", "description": "Read one of the project's files, by path.",
                                             "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
    files = {"content/plan.md": "# Plan\nThe secret word is PINEAPPLE-42.\n"}
    seen = []

    def run_tool(call, parent):
        seen.append((call["function"]["name"], parent))
        return files.get(json.loads(call["function"]["arguments"]).get("path"), "Error: no such file")

    reply = chat(app="orchestra-test", model="claude:haiku", tools=[read], run_tool=run_tool, messages=[{"role": "user", "content":
        "Read content/plan.md and tell me the secret word. Then say which tools you have, by name."}])
    assert "PINEAPPLE-42" in reply.content, f"Claude's answer: {reply.content!r}"
    assert seen == [("read_file", reply.id)]
    (ran,) = reply.ran
    assert (ran["tool"], ran["ran_by"], ran["input"], ran["failed"]) == ("read_file", "orchestra", {"path": "content/plan.md"}, False)
    assert "PINEAPPLE-42" in ran["result"]
    assert "WebSearch" not in reply.content  # given tools, it doesn't get the web ones unless asked


def test_a_symphony_session_on_claude_reads_through_orchestras_tools(agents_dir):  # noqa: F811
    claude_agent(agents_dir, "reader", ["read_file"])
    symphony = Symphony.create("project-x", app="orchestra-test", agents=["reader"], conductor="# Project X\nThe plan is in content/plan.md.\n")
    (symphony.content_dir / "plan.md").write_text("Step 1: paint the door PINEAPPLE yellow.\n")
    conversation = orchestrator.new_conversation("reader", app="orchestra-test", symphony=symphony)
    turn = conversation.turn("What colour does the plan say to paint the door? Read it first.")
    assert "pineapple" in turn.answer.lower(), f"Claude's answer: {turn.answer!r}"
    by_kind = {}
    for record in records.read("orchestra-test"):
        by_kind.setdefault(record["kind"], []).append(record)
    (model,) = by_kind["chat"]
    assert all(tool["parent"] == model["id"] and tool["approval"] == "auto-allow" for tool in by_kind["tool"])
    assert any("PINEAPPLE" in tool["result"] for tool in by_kind["tool"])
    assert {ran["ran_by"] for ran in model["response"]["ran"]} == {"orchestra"}  # no web tools: the agent's file didn't ask
    # A second turn is shown what the first one read: the plan's text is in the conversation it's sent.
    again = conversation.turn("Without reading anything again: which step number was that?")
    assert "1" in again.answer, f"Claude's answer: {again.answer!r}"
    second = [record for record in records.read("orchestra-test") if record["kind"] == "chat"][-1]
    assert any(message["role"] == "tool" and "PINEAPPLE" in message["content"] for message in second["request"]["messages"])
    conversation.end()
