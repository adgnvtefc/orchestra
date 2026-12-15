"""hosting.py, through the gateway's symphony routes: a real gateway on a free port, a scripted
model, and an app folder with one agent and one tool of its own."""

import json

import pytest

from orchestra import records
from orchestra.session import Session
from orchestra.symphony import Symphony
from orchestra.tracer import read_turns
from tests.fakes import call, reply
from tests.test_gateway import post, serve  # noqa: F401 (serve is a fixture)

APP = "remind"
BASE = f"/{APP}/symphonies"
# The app's own tool: it answers with the session and symphony it was run in.
TOOLS = '''
from orchestra.tools import Tool

def where(context):
    return f"session {context.session} in {context.symphony}"

TOOLS = [Tool(where, {"type": "function", "function": {"name": "where", "description": "Say where this runs.",
                      "parameters": {"type": "object", "properties": {}}}}, "allow")]
'''


@pytest.fixture
def project(tmp_path):
    """An app's folder: agents/helper.md, which may use the app's own tool."""
    root = tmp_path / "app"
    (root / "agents").mkdir(parents=True)
    (root / "agents" / "helper.md").write_text("---\nmodel: m\ntemperature: 0.1\nmax_steps: 3\ntools:\n  - where\n---\nHelp.\n")
    (root / "tools.py").write_text(TOOLS)
    return str(root)


def opened(url, name="ana"):
    return post(url, BASE, {"name": name, "agents": ["helper"], "conductor": "# Ana\n"})


def messages(name, session_id):
    return Session.load(Symphony.open(name, app=APP).sessions_dir, session_id).messages


class TestOpen:
    def test_makes_the_symphony_once(self, serve):
        url, _ = serve()
        assert opened(url)[2] == {"name": "ana", "created": True}
        assert opened(url)[2] == {"name": "ana", "created": False}
        assert Symphony.open("ana", app=APP).agents == ["helper"]

    def test_needs_the_key(self, serve):
        url, _ = serve()
        assert post(url, BASE, {"name": "ana", "agents": ["helper"], "conductor": "x"}, key="wrong")[0] == 401

    def test_a_missing_field_is_refused(self, serve):
        url, _ = serve()
        assert post(url, BASE, {"name": "ana"})[0] == 400


class TestTurns:
    def test_a_new_session_answers_and_can_take_another_turn(self, serve, project):
        url, fake = serve([reply("Hello."), reply("Again.")])
        opened(url)
        status, _, first = post(url, f"{BASE}/ana/sessions", {"agent": "helper", "project": project, "message": "hi"})
        assert (status, first["answer"], first["outcome"]) == (200, "Hello.", "answered")
        status, _, second = post(url, f"{BASE}/ana/sessions/{first['session']}/turns", {"message": "more"})
        assert (status, second["answer"], second["session"]) == (200, "Again.", first["session"])
        assert [m["content"] for m in messages("ana", first["session"])[1:]] == ["hi", "Hello.", "more", "Again."]
        assert next(iter(records.read(APP)))["symphony"] == "ana"  # recorded under the app, naming the symphony

    def test_the_apps_tool_is_told_its_session_and_symphony(self, serve, project):
        url, fake = serve([reply(tool_calls=[call("where")]), reply("Done.")])
        opened(url)
        _, _, body = post(url, f"{BASE}/ana/sessions", {"agent": "helper", "project": project, "message": "where?"})
        result = next(m for m in messages("ana", body["session"]) if m["role"] == "tool")
        assert result["content"] == f"session {body['session']} in ana"

    def test_a_cut_off_reply_is_not_an_answer(self, serve, project, monkeypatch):
        cut = reply("unfinished thinking")
        cut.choices[0].finish_reason = "length"
        url, _ = serve([cut])
        opened(url)
        _, _, body = post(url, f"{BASE}/ana/sessions", {"agent": "helper", "project": project, "message": "hi"})
        assert (body["answer"], body["outcome"]) == ("", "cut_off")
        assert [m["role"] for m in messages("ana", body["session"])] == ["system", "user"]  # never part of the conversation

    def test_the_agent_files_max_tokens_caps_each_call(self, serve, project):
        from pathlib import Path
        agent = Path(project) / "agents" / "helper.md"
        agent.write_text(agent.read_text().replace("max_steps: 3", "max_steps: 3\nmax_tokens: 900"))
        url, fake = serve([reply("Hello.")])
        opened(url)
        post(url, f"{BASE}/ana/sessions", {"agent": "helper", "project": project, "message": "hi"})
        assert fake.requests[0]["max_tokens"] == 900

    def test_unknown_symphony_session_or_project(self, serve, project):
        url, _ = serve([reply("Hello.")])
        assert post(url, f"{BASE}/nobody/sessions", {"agent": "helper", "project": project, "message": "hi"})[0] == 404
        opened(url)
        assert post(url, f"{BASE}/ana/sessions", {"agent": "helper", "project": "relative/path", "message": "hi"})[0] == 400
        assert post(url, f"{BASE}/ana/sessions/2026-01-01T00-00-00_helper_abcd/turns", {"message": "hi"})[0] == 404

    def test_another_apps_session_cant_be_reached(self, serve, project):
        url, _ = serve([reply("Hello.")])
        opened(url)
        _, _, body = post(url, f"{BASE}/ana/sessions", {"agent": "helper", "project": project, "message": "hi"})
        post(url, "/other/symphonies", {"name": "ana", "agents": ["helper"], "conductor": "x"})
        assert post(url, f"/other/symphonies/ana/sessions/{body['session']}/turns", {"message": "hi"})[0] == 404


class TestNotes:
    def test_a_note_is_added_with_no_model_call(self, serve, project):
        url, fake = serve([reply("Hello."), reply("Yes, at 8.")])
        opened(url)
        _, _, body = post(url, f"{BASE}/ana/sessions", {"agent": "helper", "project": project, "message": "hi"})
        path = f"{BASE}/ana/sessions/{body['session']}"
        assert post(url, f"{path}/notes", {"text": "Sent Tue 8:00 AM: gym"})[0] == 200
        assert len(fake.requests) == 1  # the note called no model
        assert messages("ana", body["session"])[-1] == {"role": "assistant", "content": "Sent Tue 8:00 AM: gym"}
        turns = read_turns(Symphony.open("ana", app=APP).sessions_dir / body["session"] / "trace.jsonl")
        assert [note["text"] for note in turns[0]["notes"]] == ["Sent Tue 8:00 AM: gym"]
        post(url, f"{path}/turns", {"message": "did it go out?"})
        assert "Sent Tue 8:00 AM: gym" in json.dumps(fake.requests[-1]["messages"])  # the next turn's model sees it

    def test_an_empty_note_is_refused(self, serve, project):
        url, _ = serve([reply("Hello.")])
        opened(url)
        _, _, body = post(url, f"{BASE}/ana/sessions", {"agent": "helper", "project": project, "message": "hi"})
        assert post(url, f"{BASE}/ana/sessions/{body['session']}/notes", {"text": "  "})[0] == 400


class TestRefusals:
    def test_a_body_that_isnt_an_object_and_an_empty_message(self, serve, project):
        url, _ = serve()
        opened(url)
        assert post(url, BASE, ["ana"])[0] == 400
        assert post(url, f"{BASE}/ana/sessions", {"agent": "helper", "project": project, "message": " "})[0] == 400


def test_a_note_outside_a_symphony(monkeypatch, project):
    """Conversation.note works for any session, not only a symphony's."""
    from pathlib import Path

    from orchestra.config import Project
    from orchestra.orchestrator import new_conversation
    from tests.fakes import FakeClient, use_model
    use_model(monkeypatch, FakeClient([]))
    conversation = new_conversation("helper", app=APP, project=Project.at(Path(project)))
    conversation.note("Sent.")
    assert conversation.session.messages[-1] == {"role": "assistant", "content": "Sent."}
