"""Compaction: a long session is sent in a shorter form, and nothing is deleted.

A scripted FakeClient stands in for the model (its replies are the summaries), and the model's
context window is set by hand: 1,000 tokens, so the limit is 500.
"""

import pytest

from orchestra import compaction, providers
from orchestra.agent import run_agent
from orchestra.providers import claude_cli, omlx
from orchestra.sandbox import Unsandboxed
from orchestra.session import MESSAGES_FILE, Session
from orchestra.tools import ToolContext, Toolset
from orchestra.tracer import Tracer, read_turns
from tests.fakes import NO_HUMAN, FakeClient, call, reply, use_model

WINDOW, OVER, UNDER = 1000, 600, 500
BIG = {"prompt_tokens": 590, "completion_tokens": 10, "total_tokens": 600}


@pytest.fixture(autouse=True)
def window(monkeypatch):
    monkeypatch.setattr(omlx, "context_window", lambda model: WINDOW)


@pytest.fixture
def session(sessions_dir):
    return Session.create(sessions_dir, "test", "SYSTEM", "v", app="orchestra-test")


def talk(session, count, start=1):
    """Add `count` short messages, m<start> onwards, the user and the assistant taking turns."""
    for number in range(start, start + count):
        session.append({"role": "user" if number % 2 else "assistant", "content": f"m{number}"})


def said(messages):
    return [message.get("content") for message in messages]


def summary_of(count, text):
    return f"[A summary, written by orchestra, of {count} earlier messages that are no longer shown here:]\n{text}"


class TestTheRule:
    def test_a_session_that_was_never_compacted_is_sent_whole(self, session):
        talk(session, 10)
        assert compaction.view(session) == list(session.messages)

    def test_under_half_the_window_nothing_happens_and_no_model_is_asked(self, session, monkeypatch):
        talk(session, 10)
        client = use_model(monkeypatch, FakeClient([]))
        assert compaction.after_call(session, "test-model", UNDER) is None
        assert client.requests == [] and compaction.load(session) is None

    def test_over_half_the_model_is_sent_the_prompt_the_oldest_3_a_summary_and_the_newest_3(self, session, monkeypatch):
        talk(session, 10)
        client = use_model(monkeypatch, FakeClient([reply("  They counted from m4 to m7.  ")]))
        did = compaction.after_call(session, "test-model", OVER)
        assert said(compaction.view(session)) == ["SYSTEM", "m1", "m2", "m3", summary_of(4, "They counted from m4 to m7."), "m8", "m9", "m10"]
        assert {key: did[key] for key in ("used", "limit", "folded")} == {"used": OVER, "limit": 500, "folded": 4}
        # the summary call was sent exactly the part that is no longer shown, and is recorded like any call
        asked = client.requests[0]["messages"][1]["content"]
        assert [f"m{n}" in asked for n in (3, 4, 7, 8)] == [False, True, True, False]
        assert did["record"] and client.requests[0]["max_tokens"] == compaction.SUMMARY_TOKENS

    def test_nothing_is_deleted(self, session, monkeypatch):
        talk(session, 10)
        before = (session.dir / MESSAGES_FILE).read_text()
        use_model(monkeypatch, FakeClient([reply("short")]))
        compaction.after_call(session, "test-model", OVER)
        assert (session.dir / MESSAGES_FILE).read_text() == before and len(session.messages) == 11
        assert said(Session.load(session.dir.parent, session.id).messages) == said(session.messages)  # and it reloads the same

    def test_what_is_added_afterwards_is_sent_after_the_newest_3(self, session, monkeypatch):
        talk(session, 10)
        use_model(monkeypatch, FakeClient([reply("short")]))
        compaction.after_call(session, "test-model", OVER)
        talk(session, 2, start=11)
        assert said(compaction.view(session))[-5:] == ["m8", "m9", "m10", "m11", "m12"]

    def test_the_next_compaction_folds_the_old_summary_and_what_followed_it_into_a_new_one(self, session, monkeypatch):
        talk(session, 10)
        client = use_model(monkeypatch, FakeClient([reply("first summary"), reply("second summary")]))
        compaction.after_call(session, "test-model", OVER)
        talk(session, 4, start=11)
        did = compaction.after_call(session, "test-model", OVER)
        assert said(compaction.view(session)) == ["SYSTEM", "m1", "m2", "m3", summary_of(8, "second summary"), "m12", "m13", "m14"]
        asked = client.requests[1]["messages"][1]["content"]
        assert "first summary" in asked and [f"m{n}\n" in asked + "\n" for n in (7, 8, 11, 12)] == [False, True, True, False]
        assert (did["folded"], compaction.load(session)["times"]) == (8, 2)

    def test_with_nothing_between_the_oldest_and_the_newest_there_is_nothing_to_summarize(self, session, monkeypatch):
        talk(session, 6)
        client = use_model(monkeypatch, FakeClient([]))
        assert compaction.after_call(session, "test-model", OVER) is None and client.requests == []

    def test_a_model_whose_window_is_not_known_is_never_compacted(self, session, monkeypatch):
        talk(session, 10)
        monkeypatch.setattr(omlx, "context_window", lambda model: None)
        assert compaction.after_call(session, "test-model", 10**9) is None

    def test_a_summary_that_was_cut_off_is_not_used(self, session, monkeypatch):
        talk(session, 10)
        cut = reply("unfinished thinking")
        cut.choices[0].finish_reason = "length"
        use_model(monkeypatch, FakeClient([cut, reply("")]))
        for _ in range(2):  # cut off, then empty
            assert compaction.after_call(session, "test-model", OVER)["failed"] == "the summary was cut off or empty"
        assert compaction.load(session) is None and compaction.view(session) == list(session.messages)


class TestToolCallsStayWhole:
    def test_a_tool_call_among_the_oldest_keeps_its_results_and_one_among_the_newest_keeps_its_call(self, session, monkeypatch):
        session.append({"role": "user", "content": "m1"})
        session.append({"role": "assistant", "content": None, "tool_calls": [call("echo", {"text": "a"}, call_id="c1"), call("echo", {"text": "b"}, call_id="c2")]})
        session.append({"role": "tool", "tool_call_id": "c1", "content": "result a"})  # the 3rd oldest
        session.append({"role": "tool", "tool_call_id": "c2", "content": "result b"})  # the 4th: kept too
        talk(session, 6, start=5)
        session.append({"role": "assistant", "content": None, "tool_calls": [call("echo", {"text": "c"}, call_id="c3"), call("echo", {"text": "d"}, call_id="c4")]})
        session.append({"role": "tool", "tool_call_id": "c3", "content": "result c"})  # the 3rd newest
        session.append({"role": "tool", "tool_call_id": "c4", "content": "result d"})
        session.append({"role": "assistant", "content": "done"})
        client = use_model(monkeypatch, FakeClient([reply("the middle")]))
        compaction.after_call(session, "test-model", OVER)
        sent = compaction.view(session)
        assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "tool", "user", "assistant", "tool", "tool", "assistant"]
        assert said(sent)[5] == summary_of(6, "the middle")
        asked = client.requests[0]["messages"][1]["content"]
        assert "result b" not in asked and "result c" not in asked and "m5" in asked and "m10" in asked

    def test_tool_calls_in_the_summarized_part_are_written_out_for_the_summary(self, session, monkeypatch):
        talk(session, 3)
        session.append({"role": "assistant", "content": None, "tool_calls": [call("read_file", {"path": "plan.md"}, call_id="c1")]})
        session.append({"role": "tool", "tool_call_id": "c1", "content": "the plan's text"})
        talk(session, 4, start=6)
        client = use_model(monkeypatch, FakeClient([reply("read the plan")]))
        compaction.after_call(session, "test-model", OVER)
        asked = client.requests[0]["messages"][1]["content"]
        assert "[assistant used the tool read_file]" in asked and "plan.md" in asked and "[tool result]\nthe plan's text" in asked


class TestStillTooLong:
    """_fit: what's kept is cut by position, oldest first, when it is still over the limit."""

    def state(self, session):
        return {"head": [1, 4], "summary": "S" * 300, "upto": 8, "folded": 4, "times": 1}

    def long(self, session):
        for number in range(1, 11):
            session.append({"role": "user" if number % 2 else "assistant", "content": f"m{number} " + "x" * 300})
        return session.messages

    def test_under_the_limit_nothing_is_cut(self, session):
        messages = self.long(session)
        assert compaction._fit(messages, self.state(session), 10_000) == self.state(session)

    def test_the_oldest_go_first_one_at_a_time_then_the_summary_then_the_older_of_the_newest(self, session):
        messages = self.long(session)
        sizes = {limit: compaction._fit(messages, self.state(session), limit) for limit in (720, 500, 360, 240, 130, 1)}
        assert [(s["head"], bool(s["summary"]), s["upto"]) for s in sizes.values()] == [
            ([2, 4], True, 8),   # one of the oldest 3 gone
            ([4, 4], True, 8),   # all three
            ([4, 4], False, 8),  # then the summary
            ([4, 4], False, 9),  # then the oldest of the newest 3
            ([4, 4], False, 10),  # down to the newest message
            ([4, 4], False, 10),  # which is never cut, however small the limit
        ]

    def test_the_newest_message_keeps_its_tool_call(self, session):
        talk(session, 8)
        session.append({"role": "assistant", "content": None, "tool_calls": [call("echo", {"text": "x" * 600}, call_id="c1")]})
        session.append({"role": "tool", "tool_call_id": "c1", "content": "y" * 600})
        state = compaction._fit(session.messages, {"head": [4, 4], "summary": None, "upto": 8, "folded": 4, "times": 1}, 1)
        assert state["upto"] == 9  # the call and its result, together


class TestInATurn:
    """The agent loop: compaction happens right after the model call that went over."""

    def turn(self, session, task, tracer=None):
        toolset = Toolset([], NO_HUMAN, ToolContext(workspace=session.dir, sandbox=Unsandboxed()))
        config = {"model": "test-model", "temperature": 0.3, "max_steps": 3, "system_prompt": "SYSTEM"}
        with (tracer or Tracer(session.trace_path, turn=session.next_turn)) as tracer:
            return run_agent(task, session, config, toolset, tracer)

    def test_a_call_over_the_limit_compacts_and_the_next_call_is_sent_the_shorter_form(self, session, monkeypatch):
        talk(session, 10)
        client = use_model(monkeypatch, FakeClient([reply("answer one", usage=BIG), reply("what m4 to m10 said"), reply("answer two")]))
        assert self.turn(session, "question one") == "answer one"  # the answer comes back as usual
        assert self.turn(session, "question two") == "answer two"
        assert said(client.requests[2]["messages"]) == ["SYSTEM", "m1", "m2", "m3", summary_of(6, "what m4 to m10 said"),
                                                         "m10", "question one", "answer one", "question two"]
        assert client.requests[1]["messages"][0]["content"] == compaction.SUMMARIZE
        first, second = read_turns(session.trace_path)
        assert [step["kind"] for step in first["steps"]] == ["model_call", "compaction"]
        assert (first["steps"][1]["folded"], first["steps"][1]["failed"], bool(first["steps"][1]["record"])) == (6, None, True)
        assert [step["kind"] for step in second["steps"]] == ["model_call"]  # that call was small: nothing more to do

    def test_a_summary_call_that_fails_never_costs_the_turn_its_answer(self, session, monkeypatch):
        talk(session, 10)
        use_model(monkeypatch, FakeClient([reply("answer one", usage=BIG), ConnectionError("the server went away")]))
        assert self.turn(session, "question one") == "answer one"
        step = read_turns(session.trace_path)[0]["steps"][1]
        assert step["kind"] == "compaction" and "the server went away" in step["failed"]
        assert compaction.load(session) is None

    def test_a_tool_using_turn_is_compacted_between_its_steps(self, session, monkeypatch, fake_tools):
        talk(session, 10)
        client = use_model(monkeypatch, FakeClient([reply(tool_calls=[call("echo", {"text": "hi"}, call_id="c1")], usage=BIG),
                                                    reply("the summary"), reply("done")]))
        toolset = Toolset(["echo"], NO_HUMAN, ToolContext(workspace=session.dir, sandbox=Unsandboxed()))
        config = {"model": "test-model", "temperature": 0.3, "max_steps": 3, "system_prompt": "SYSTEM"}
        with Tracer(session.trace_path) as tracer:
            assert run_agent("use the tool", session, config, toolset, tracer) == "done"
        sent = client.requests[2]["messages"]  # the step after the compaction: the call is still with its result
        assert [m["role"] for m in sent] == ["system", "user", "assistant", "user", "user", "user", "assistant", "tool"]
        assert said(sent)[4:6] == [summary_of(7, "the summary"), "use the tool"]


class TestTheWindow:
    def test_the_local_models_window_is_what_the_server_lists(self, monkeypatch):
        monkeypatch.undo()  # the real omlx.context_window, not this file's stand-in
        monkeypatch.setattr(omlx, "models", lambda: {"data": [{"id": "big", "max_model_len": 262144}, {"id": "unsaid"}]})
        monkeypatch.setattr(omlx, "_windows", {})
        assert (providers.context_window("big"), providers.context_window("unsaid"), providers.context_window("absent")) == (262144, None, None)
        monkeypatch.setattr(omlx, "models", lambda: pytest.fail("asked the server again"))
        assert providers.context_window("big") == 262144  # remembered: a model's window doesn't change

    def test_claudes_is_a_fixed_floor(self):
        assert providers.context_window("claude:sonnet") == claude_cli.CONTEXT_WINDOW == 200_000


def test_a_sessions_page_shows_where_it_was_compacted():
    from orchestra.interfaces import pages
    record = {"id": "chat_1", "seconds": 2.0, "response": {"content": "They agreed on the plan."}}
    steps = [{"kind": "compaction", "record": "chat_1", "folded": 40, "failed": None},
             {"kind": "compaction", "record": None, "folded": None, "failed": "ConnectionError: gone"}]
    turn = {"turn": 1, "task": "hi", "started": "2026-12-18T08:00:00", "outcome": "answered", "error": None, "steps": steps, "notes": []}
    meta = {"id": "s1", "agent": "helper", "created": "2026-12-18T08:00:00", "symphony": None}
    html = pages.session("remind", ["remind"], meta, [turn], {"chat_1": record})
    assert "compacted · 40 earlier messages are now sent as this summary" in html and "They agreed on the plan." in html
    assert "compaction didn't happen" in html and "ConnectionError: gone" in html
