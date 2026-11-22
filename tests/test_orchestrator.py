"""The orchestrator: wiring config -> session -> toolset -> agent, and the CLI."""

import json
import re
from pathlib import Path

import pytest

from orchestra import config, orchestrator
from orchestra.config import Project
from orchestra.policy import deny_all
from orchestra.tools import Toolset
from tests.test_records import read_log
from tests.fakes import FakeClient, always, call, reply, use_model

YES = lambda name, arguments: None  # an approver that approves everything (tests only)


@pytest.fixture
def agents_dir(tmp_path, monkeypatch):
    """A temp agents/ folder the orchestrator reads from, plus a FakeClient it builds."""
    directory = tmp_path / "agents"
    directory.mkdir()
    monkeypatch.chdir(tmp_path)  # a temp project: its agents/ is found by walking up from here
    return directory


def write_agent(directory, name, tools=None, prompt="Test prompt."):
    tools_yaml = "" if tools is None else "tools:\n" + "".join(f"  - {t}\n" for t in tools)
    (directory / f"{name}.md").write_text(f"---\nmodel: m\ntemperature: 0.1\nmax_steps: 3\n{tools_yaml}---\n{prompt}\n")


@pytest.fixture
def captured_run(monkeypatch):
    """Replace the model and run_agent; record what the orchestrator hands the agent."""
    seen = {}

    def fake_run_agent(task, session, config, toolset, tracer):
        seen.update(task=task, session=session, config=config, toolset=toolset, tracer=tracer)
        return "agent result"

    use_model(monkeypatch, FakeClient([reply("unused")]))
    monkeypatch.setattr(orchestrator, "run_agent", fake_run_agent)
    return seen


class TestRun:
    def test_wires_config_and_toolset(self, agents_dir, captured_run):
        write_agent(agents_dir, "base", tools=["read_file", "bash"])
        assert orchestrator.run("a task", app="orchestra-test") == "agent result"
        assert captured_run["task"] == "a task"
        assert captured_run["config"]["model"] == "m"
        assert captured_run["config"]["system_prompt"] == "Test prompt."
        assert isinstance(captured_run["toolset"], Toolset)
        assert list(captured_run["toolset"].tools) == ["read_file", "bash"]
        assert captured_run["toolset"].policy.approver is deny_all  # safe default: nobody to ask

    def test_approver_is_passed_through(self, agents_dir, captured_run):
        # the interface decides how "ask" gets answered; the orchestrator just uses it
        write_agent(agents_dir, "base", tools=["bash"])
        orchestrator.run("t", app="orchestra-test", approver=YES)
        assert captured_run["toolset"].policy.approver is YES

    def test_default_agent_is_base(self, agents_dir, captured_run):
        write_agent(agents_dir, "base", prompt="I am base.")
        orchestrator.run("t", app="orchestra-test")
        assert captured_run["config"]["system_prompt"] == "I am base."

    def test_named_agent(self, agents_dir, captured_run):
        write_agent(agents_dir, "base")
        write_agent(agents_dir, "reader", tools=["read_file"], prompt="I am reader.")
        orchestrator.run("t", app="orchestra-test", agent_name="reader")
        assert captured_run["config"]["system_prompt"] == "I am reader."
        assert list(captured_run["toolset"].tools) == ["read_file"]

    def test_no_tools_key_means_no_tools(self, agents_dir, captured_run):
        # Access is opt-in: forgetting `tools:` must not hand out bash.
        write_agent(agents_dir, "base", tools=None)
        orchestrator.run("t", app="orchestra-test")
        assert captured_run["toolset"].tools == {}

    def test_unknown_agent(self, agents_dir, captured_run):
        with pytest.raises(FileNotFoundError):
            orchestrator.run("t", app="orchestra-test", agent_name="ghost")

    def test_tool_typo_fails_before_any_model_call(self, agents_dir, captured_run):
        write_agent(agents_dir, "base", tools=["read_fle"])
        with pytest.raises(ValueError, match="read_fle"):
            orchestrator.run("t", app="orchestra-test")
        assert captured_run == {}  # the agent never started

    def test_config_includes_agent_name(self, agents_dir, captured_run):
        write_agent(agents_dir, "reader")
        orchestrator.run("t", app="orchestra-test", agent_name="reader")
        assert captured_run["config"]["name"] == "reader"

    def test_end_to_end_with_fake_model(self, agents_dir, monkeypatch):
        # Not mocking run_agent: the real loop runs, only the model is scripted.
        write_agent(agents_dir, "base", tools=["read_file"])
        client = FakeClient([reply("hello from the fake model")])
        use_model(monkeypatch, client)
        assert orchestrator.run("say hi", app="orchestra-test") == "hello from the fake model"
        assert client.requests[0]["messages"][0]["content"] == "Test prompt."


class TestSessionsAndTraces:
    """Each `orchestra "task"` run is a new session with one turn: sessions/<id>/trace.jsonl."""

    @pytest.fixture
    def fake_model(self, agents_dir, monkeypatch):
        write_agent(agents_dir, "base", tools=["read_file"], prompt="Pinned prompt.")
        use_model(monkeypatch, FakeClient([reply("the answer")]))

    def session_dirs(self, sessions_dir):
        return sorted(p for p in sessions_dir.iterdir() if p.is_dir())

    def read(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_each_run_is_a_new_session(self, fake_model, sessions_dir, monkeypatch):
        orchestrator.run("t", app="orchestra-test")
        use_model(monkeypatch, FakeClient([reply("again")]))
        orchestrator.run("t", app="orchestra-test")
        assert len(self.session_dirs(sessions_dir)) == 2

    def test_session_folder_contents(self, fake_model, sessions_dir):
        orchestrator.run("t", app="orchestra-test")
        (session,) = self.session_dirs(sessions_dir)
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}_base_[0-9a-f]{4}", session.name)
        assert sorted(p.name for p in session.iterdir()) == ["messages.jsonl", "session.json", "trace.jsonl", "workspace"]

    def test_session_records_agent_and_version(self, fake_model, sessions_dir):
        orchestrator.run("t", app="orchestra-test")
        (session,) = self.session_dirs(sessions_dir)
        meta = json.loads((session / "session.json").read_text())
        trace = self.read(session / "trace.jsonl")
        assert meta["agent"] == "base"
        assert meta["agent_version"] == trace[0]["agent_version"]  # same config, same hash

    def test_messages_saved(self, fake_model, sessions_dir):
        orchestrator.run("say hi", app="orchestra-test")
        (session,) = self.session_dirs(sessions_dir)
        assert self.read(session / "messages.jsonl") == [
            {"role": "system", "content": "Pinned prompt."},
            {"role": "user", "content": "say hi"},
            {"role": "assistant", "content": "the answer"},
        ]

    def test_trace_contents(self, fake_model, sessions_dir):
        orchestrator.run("say hi", app="orchestra-test")
        (session,) = self.session_dirs(sessions_dir)
        events = self.read(session / "trace.jsonl")
        assert [e["event"] for e in events] == ["turn_start", "model_call", "turn_end"]
        assert (events[0]["turn"], events[0]["task"]) == (1, "say hi")
        assert events[0]["approver"] == "deny_all"  # run()'s default
        assert (events[-1]["turn"], events[-1]["outcome"]) == (1, "answered")

    def test_approver_is_visible_in_trace(self, fake_model, sessions_dir):
        def ask_nobody(name, arguments):
            return "no"

        orchestrator.run("t", app="orchestra-test", approver=ask_nobody)
        (session,) = self.session_dirs(sessions_dir)
        assert self.read(session / "trace.jsonl")[0]["approver"] == "ask_nobody"

    def test_crashed_run_still_leaves_session_and_trace(self, agents_dir, sessions_dir, monkeypatch):
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([]))  # first model call fails
        with pytest.raises(AssertionError):
            orchestrator.run("t", app="orchestra-test")
        (session,) = self.session_dirs(sessions_dir)
        assert self.read(session / "trace.jsonl")[-1]["outcome"] == "crashed"
        assert self.read(session / "messages.jsonl")[-1] == {"role": "user", "content": "t"}  # saved before the crash


class TestWorkspaces:
    """Where the agent works: --workspace, then the agent file's `workspace:`, then a fresh folder."""

    @pytest.fixture
    def writes_a_file(self, agents_dir, monkeypatch):
        """A fake model that writes marker.txt, then answers."""
        from tests.fakes import call

        def install(workspace_line=""):
            (agents_dir / "base.md").write_text(
                f"---\nmodel: m\ntemperature: 0.1\nmax_steps: 3\ntools:\n  - write_file\n{workspace_line}---\nPrompt.\n"
            )
            replies = [reply(tool_calls=[call("write_file", {"path": "marker.txt", "content": "hi"})]), reply("done")]
            use_model(monkeypatch, FakeClient(replies))

        return install

    def only_session(self, sessions_dir):
        (session,) = [p for p in sessions_dir.iterdir() if p.is_dir()]
        return session

    def test_default_fresh_folder_inside_the_session(self, writes_a_file, sessions_dir):
        writes_a_file()
        orchestrator.run("t", app="orchestra-test")
        assert (self.only_session(sessions_dir) / "workspace" / "marker.txt").read_text() == "hi"

    def test_cli_workspace(self, writes_a_file, sessions_dir, tmp_path):
        writes_a_file()
        project = tmp_path / "project"
        project.mkdir()
        orchestrator.run("t", app="orchestra-test", workspace=project)
        assert (project / "marker.txt").read_text() == "hi"
        meta = json.loads((self.only_session(sessions_dir) / "session.json").read_text())
        assert meta["workspace"] == str(project.resolve())

    def test_agent_file_workspace(self, writes_a_file, tmp_path):
        project = tmp_path / "from_config"
        project.mkdir()
        writes_a_file(f"workspace: {project}\n")
        orchestrator.run("t", app="orchestra-test")
        assert (project / "marker.txt").read_text() == "hi"

    def test_cli_wins_over_agent_file(self, writes_a_file, tmp_path):
        from_config, from_cli = tmp_path / "from_config", tmp_path / "from_cli"
        from_config.mkdir(), from_cli.mkdir()
        writes_a_file(f"workspace: {from_config}\n")
        orchestrator.run("t", app="orchestra-test", workspace=from_cli)
        assert (from_cli / "marker.txt").exists()
        assert not (from_config / "marker.txt").exists()

    @pytest.mark.parametrize("source", ["cli", "config"])
    def test_missing_folder_fails_before_anything_is_created(self, writes_a_file, sessions_dir, tmp_path, source):
        missing = tmp_path / "typo"
        writes_a_file(f"workspace: {missing}\n" if source == "config" else "")
        with pytest.raises(ValueError, match="not an existing folder"):
            orchestrator.run("t", app="orchestra-test", workspace=missing if source == "cli" else None)
        assert not missing.exists()  # not quietly created
        assert not sessions_dir.exists() or not any(sessions_dir.iterdir())  # no session either

    def test_workspace_is_part_of_the_agent_version(self, tmp_path):
        from orchestra.provenance import agent_version
        base = {"model": "m", "system_prompt": "p"}
        assert agent_version(base) != agent_version({**base, "workspace": str(tmp_path)})


class TestEnvironments:
    """A session's workspace is set up from its environment before the first turn."""

    @pytest.fixture
    def setup_env(self, agents_dir, tmp_path, monkeypatch):
        """Write environments/greet.yaml and an agent using it; the fake model runs `echo $GREETING`."""
        from tests.fakes import call

        envs = tmp_path / "environments"
        envs.mkdir()
        (envs / "greet.yaml").write_text(
            "setup:\n  - echo built > made.txt\nenv:\n  GREETING: hello\nprompt: |\n  You have made.txt.\n"
        )
        (envs / "broken.yaml").write_text("setup:\n  - exit 3\n")

        def install(environment_line="environment: greet\n", replies=None):
            (agents_dir / "base.md").write_text(
                f"---\nmodel: m\ntemperature: 0.1\nmax_steps: 3\ntools:\n  - bash\n{environment_line}---\nBase prompt.\n"
            )
            replies = replies or [reply(tool_calls=[call("bash", {"command": 'echo "[$GREETING]"'})]), reply("done")]
            client = FakeClient(replies)
            use_model(monkeypatch, client)
            return client

        install.envs = envs
        return install

    def only_session(self, sessions_dir):
        (session,) = [p for p in sessions_dir.iterdir() if p.is_dir()]
        return session

    def test_workspace_is_set_up_before_the_first_turn(self, setup_env, sessions_dir):
        setup_env()
        orchestrator.run("t", app="orchestra-test", approver=YES)
        assert (self.only_session(sessions_dir) / "workspace" / "made.txt").read_text() == "built\n"

    def test_agent_commands_see_the_environment(self, setup_env):
        client = setup_env()
        orchestrator.run("t", app="orchestra-test", approver=YES)
        tool_result = [m for m in client.requests[1]["messages"] if m["role"] == "tool"][0]["content"]
        assert tool_result.startswith("[hello]")

    def test_prompt_is_added_to_the_system_prompt(self, setup_env):
        client = setup_env()
        orchestrator.run("t", app="orchestra-test", approver=YES)
        assert client.requests[0]["messages"][0]["content"] == "Base prompt.\n\nYou have made.txt."

    def test_recorded_in_session_and_trace(self, setup_env, sessions_dir):
        setup_env()
        orchestrator.run("t", app="orchestra-test", approver=YES)
        session = self.only_session(sessions_dir)
        meta = json.loads((session / "session.json").read_text())
        assert meta["environment"]["name"] == "greet"
        assert meta["environment"]["variables"] == {"GREETING": "hello"}
        # the environment is part of the agent's definition, so the turn's agent_version covers it
        start = json.loads((session / "trace.jsonl").read_text().splitlines()[0])
        assert start["agent_version"] == meta["agent_version"]

    def test_environment_content_changes_the_agent_version(self, setup_env, sessions_dir):
        setup_env()
        orchestrator.run("t", app="orchestra-test", approver=YES)
        (setup_env.envs / "greet.yaml").write_text("env:\n  GREETING: changed\n")
        setup_env()
        orchestrator.run("t", app="orchestra-test", approver=YES)
        versions = {json.loads((s / "session.json").read_text())["agent_version"] for s in sessions_dir.iterdir()}
        assert len(versions) == 2  # same agent file, different environment content: a different agent

    def test_cli_none_overrides_agent_file(self, setup_env, sessions_dir):
        client = setup_env()
        orchestrator.run("t", app="orchestra-test", approver=YES, environment="none")
        assert not (self.only_session(sessions_dir) / "workspace" / "made.txt").exists()
        assert client.requests[0]["messages"][0]["content"] == "Base prompt."

    def test_cli_names_an_environment(self, setup_env, sessions_dir):
        setup_env(environment_line="")
        orchestrator.run("t", app="orchestra-test", approver=YES, environment="greet")
        assert (self.only_session(sessions_dir) / "workspace" / "made.txt").exists()

    def test_unknown_environment_fails_before_anything_is_created(self, setup_env, sessions_dir):
        setup_env(environment_line="environment: nope\n")
        with pytest.raises(Exception, match="no environment 'nope'"):
            orchestrator.run("t", app="orchestra-test", approver=YES)
        assert not sessions_dir.exists() or not any(sessions_dir.iterdir())

    def test_failed_setup_leaves_no_session(self, setup_env, sessions_dir):
        setup_env(environment_line="environment: broken\n")
        with pytest.raises(Exception, match="exit 3"):
            orchestrator.run("t", app="orchestra-test", approver=YES)
        assert not any(sessions_dir.iterdir())

    def test_tool_typo_fails_before_anything_is_created(self, setup_env, agents_dir, sessions_dir):
        (agents_dir / "base.md").write_text("---\nmodel: m\ntemperature: 0.1\nmax_steps: 3\ntools:\n  - bsh\n---\nP\n")
        with pytest.raises(ValueError, match="bsh"):
            orchestrator.run("t", app="orchestra-test", approver=YES)
        assert not sessions_dir.exists() or not any(sessions_dir.iterdir())


class TestConversation:
    """The API interfaces drive: new / resume a conversation, run turns, repair."""

    def test_turn_returns_answer_and_totals(self, agents_dir, monkeypatch):
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([reply("hi")]))
        result = orchestrator.new_conversation("base", app="orchestra-test").turn("t")
        assert result.answer == "hi"
        assert (result.summary["event"], result.summary["steps"]) == ("turn_end", 1)

    def test_turn_passes_events_to_the_interface(self, agents_dir, monkeypatch):
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([reply("hi")]))
        seen = []
        orchestrator.new_conversation("base", app="orchestra-test").turn("t", on_event=seen.append)
        assert [e["event"] for e in seen] == ["turn_start", "model_call", "turn_end"]

    def test_sandboxed_by_default(self, agents_dir, monkeypatch):
        from orchestra.sandbox import default_sandbox
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([reply("hi")]))
        conv = orchestrator.new_conversation("base", app="orchestra-test")
        assert conv.toolset.context.sandbox == default_sandbox()
        conv.turn("t")
        start = __import__("json").loads(conv.session.trace_path.read_text().splitlines()[0])
        assert start["sandbox"] == default_sandbox().name  # recorded in the trace

    @pytest.mark.parametrize("start", ["new", "resume"])
    def test_auto_approval_without_sandbox_is_refused_up_front(self, agents_dir, sessions_dir, monkeypatch, start):
        from orchestra.policy import approve_all
        from orchestra.sandbox import Unsandboxed
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([reply("hi")]))
        existing = orchestrator.new_conversation("base", app="orchestra-test").session.id if start == "resume" else None
        before = sorted(sessions_dir.iterdir()) if sessions_dir.exists() else []
        with pytest.raises(ValueError, match="needs the sandbox"):
            if start == "new":
                orchestrator.new_conversation("base", app="orchestra-test", approver=approve_all, sandbox=Unsandboxed())
            else:
                orchestrator.resume_conversation(existing, approver=approve_all, sandbox=Unsandboxed())
        after = sorted(sessions_dir.iterdir()) if sessions_dir.exists() else []
        assert after == before  # nothing was created

    def test_environment_sandbox_rules_are_applied(self, agents_dir, tmp_path, monkeypatch):
        from orchestra.sandbox import Seatbelt, available
        if not available():
            pytest.skip("needs macOS sandbox-exec")
        (tmp_path / "environments").mkdir()
        (tmp_path / "environments" / "net.yaml").write_text("sandbox:\n  readable: [/opt/x]\n  network: true\n")
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([]))
        conv = orchestrator.new_conversation("base", app="orchestra-test", environment="net", sandbox=Seatbelt())
        sandbox = conv.toolset.context.sandbox
        assert (sandbox.network, sandbox.readable) == (True, (Path("/opt/x"),))  # the interface's Seatbelt + the env's rules

    def test_sandbox_is_passed_through(self, agents_dir, monkeypatch):
        from orchestra.sandbox import Unsandboxed
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([reply("hi")]))
        assert orchestrator.new_conversation("base", app="orchestra-test", sandbox=Unsandboxed()).toolset.context.sandbox == Unsandboxed()

    def test_turns_share_the_session(self, agents_dir, monkeypatch):
        write_agent(agents_dir, "base")
        client = FakeClient([reply("one"), reply("two")])
        use_model(monkeypatch, client)
        conv = orchestrator.new_conversation("base", app="orchestra-test")
        conv.turn("first")
        conv.turn("second")
        assert conv.session.next_turn == 3
        assert client.requests[1]["messages"][-2]["content"] == "one"

    def test_calls_are_recorded_under_the_app(self, agents_dir, monkeypatch, orchestra_dir):
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([reply("one"), reply("two")]))
        conv = orchestrator.new_conversation("base", app="jewels")
        conv.turn("first")
        use_model(monkeypatch, FakeClient([reply("two")]))
        orchestrator.resume_conversation(conv.session.id).turn("second")  # a resumed session keeps its app
        calls = read_log(orchestra_dir, "jewels")
        assert [c["response"]["content"] for c in calls] == ["one", "two"]
        assert {c["session"] for c in calls} == {conv.session.id}

    def test_a_bad_app_fails_before_any_session_exists(self, agents_dir, sessions_dir):
        write_agent(agents_dir, "base")
        with pytest.raises(ValueError, match="app must be a plain name"):
            orchestrator.new_conversation("base", app="../escape")
        assert not sessions_dir.exists() or not any(sessions_dir.iterdir())

    def test_resume(self, agents_dir, monkeypatch):
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([reply("one")]))
        first = orchestrator.new_conversation("base", app="orchestra-test")
        first.turn("first")
        assert orchestrator.session_exists(first.session.id)
        use_model(monkeypatch, FakeClient([reply("two")]))
        again = orchestrator.resume_conversation(first.session.id)
        assert again.session.dir == first.session.dir
        assert again.turn("second").answer == "two"
        assert again.session.next_turn == 3

    def test_session_exists(self):
        assert not orchestrator.session_exists("no-such-session")

    def test_missing_key_reaches_the_caller_as_an_exception(self, agents_dir, monkeypatch):
        from orchestra.providers import MissingAPIKey
        write_agent(agents_dir, "base")
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        try:
            orchestrator.new_conversation("base", app="orchestra-test")
        except Exception as e:  # what a host program would write
            assert isinstance(e, MissingAPIKey)
        else:
            raise AssertionError("expected MissingAPIKey")

    def test_orchestrator_never_touches_the_terminal(self):
        # Interfaces do the reading and printing; the orchestrator only wires things.
        source = Path(orchestrator.__file__).read_text()
        assert "input(" not in source and "print(" not in source



class TestLibraryUse:
    """Using the harness from another project: its own config root, its own tools."""

    def test_extra_tool_end_to_end(self, agents_dir, monkeypatch):
        from orchestra.tools import Tool
        from tests.fakes import call

        def weather(ctx, city: str) -> str:
            return f"sunny in {city}"

        schema = {"type": "function", "function": {"name": "weather", "description": "the weather",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
        (agents_dir / "forecaster.md").write_text("---\nmodel: m\ntemperature: 0.1\nmax_steps: 3\ntools:\n  - weather\n---\nP\n")
        client = FakeClient([reply(tool_calls=[call("weather", {"city": "Paris"})]), reply("It's sunny.")])
        use_model(monkeypatch, client)
        project = Project.find(agents_dir, [Tool(fn=weather, schema=schema, permission="allow")])
        conv = orchestrator.new_conversation("forecaster", app="orchestra-test", project=project)
        assert conv.turn("weather in Paris?").answer == "It's sunny."
        assert client.requests[0]["tools"][0]["function"]["name"] == "weather"  # the model was shown it
        assert client.requests[1]["messages"][-1]["content"] == "sunny in Paris"  # and it ran

    def test_explicit_config_root_from_anywhere(self, tmp_path, monkeypatch):
        project = tmp_path / "other-project"
        (project / "agents").mkdir(parents=True)
        write_agent(project / "agents", "base", prompt="Other project's agent.")
        monkeypatch.chdir(tmp_path)  # tmp_path itself has no agents/
        client = FakeClient([reply("hi")])
        use_model(monkeypatch, client)
        orchestrator.new_conversation("base", app="orchestra-test", project=Project(project)).turn("t")
        assert client.requests[0]["messages"][0]["content"] == "Other project's agent."

    def test_session_records_its_config_root(self, agents_dir, monkeypatch):
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([reply("hi")]))
        conv = orchestrator.new_conversation("base", app="orchestra-test")
        assert conv.session.config_root == agents_dir.parent.resolve()

    def test_resume_reads_the_sessions_own_agent_file(self, agents_dir, tmp_path, monkeypatch):
        write_agent(agents_dir, "base", tools=["read_file"])
        use_model(monkeypatch, FakeClient([reply("one")]))
        first = orchestrator.new_conversation("base", app="orchestra-test")
        first.turn("t")
        elsewhere = tmp_path / "elsewhere"
        (elsewhere / "agents").mkdir(parents=True)
        write_agent(elsewhere / "agents", "base", tools=["bash"])  # a different "base"
        monkeypatch.chdir(elsewhere)
        use_model(monkeypatch, FakeClient([reply("two")]))
        again = orchestrator.resume_conversation(first.session.id)
        assert list(again.toolset.tools) == ["read_file"]  # the original project's agent, not the nearby one


class TestWhereSessionsLive:
    """Each app's sessions are in ~/.orchestra/<app>/sessions/; resuming finds one by id alone."""

    @pytest.fixture
    def answers(self, agents_dir, monkeypatch):
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient(always(lambda: reply("ok"))))

    def test_in_the_apps_folder(self, answers, orchestra_dir):
        conv = orchestrator.new_conversation("base", app="jewels")
        assert conv.session.dir == orchestra_dir / "jewels" / "sessions" / conv.session.id

    def test_found_by_id_whichever_app(self, answers, orchestra_dir):
        a = orchestrator.new_conversation("base", app="jewels").session
        b = orchestrator.new_conversation("base", app="chaos").session
        assert orchestrator.find_session(a.id) == orchestra_dir / "jewels" / "sessions"
        assert orchestrator.find_session(b.id) == orchestra_dir / "chaos" / "sessions"
        assert orchestrator.resume_conversation(b.id).session.app == "chaos"

    def test_sessions_from_before_apps_still_resume(self, answers, orchestra_dir):
        conv = orchestrator.new_conversation("base", app="orchestra-cli")
        old = orchestra_dir / "sessions"  # where every session used to go
        old.mkdir()
        conv.session.dir.rename(old / conv.session.id)
        assert orchestrator.find_session(conv.session.id) == old
        assert orchestrator.resume_conversation(conv.session.id).turn("again").answer == "ok"

    @pytest.mark.parametrize("session_id", ["nope", "", "../jewels", ".hidden", "a/b"])
    def test_not_found(self, answers, session_id):
        assert orchestrator.find_session(session_id) is None
        assert not orchestrator.session_exists(session_id)

    def test_resuming_an_unknown_session(self, answers):
        with pytest.raises(ValueError, match="no session 'nope'"):
            orchestrator.resume_conversation("nope")



class TestSymphonySessions:
    """new_conversation(symphony=...): a session kept in a symphony, running one of its agents."""

    @pytest.fixture
    def night(self, agents_dir, monkeypatch):
        from orchestra.symphony import Symphony
        write_agent(agents_dir, "planner", prompt="Plan the night.")
        write_agent(agents_dir, "builder", tools=["read_file"], prompt="Build it.")
        write_agent(agents_dir, "outsider")
        use_model(monkeypatch, FakeClient(always(lambda: reply("ok"))))
        return Symphony.create("night-1", app="chaos", agents=["planner", "builder"], conductor="# Night 1\n")

    def test_sessions_live_in_the_symphony(self, night):
        conv = orchestrator.new_conversation("planner", app="chaos", symphony=night)
        assert conv.session.dir == night.sessions_dir / conv.session.id
        assert conv.session.symphony == "night-1"

    def test_each_session_runs_one_of_its_agents(self, night):
        planner = orchestrator.new_conversation("planner", app="chaos", symphony=night)
        builder = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        assert (planner.session.agent, builder.session.agent) == ("planner", "builder")
        assert planner.session.messages[0]["content"].startswith("Plan the night.\n\n## The symphony")
        assert list(builder.toolset.tools) == ["read_file"]
        assert sorted(p.name for p in night.sessions_dir.iterdir()) == sorted([planner.session.id, builder.session.id])

    def test_an_agent_it_doesnt_list_is_refused_before_anything_is_made(self, night):
        with pytest.raises(ValueError, match=r"'outsider' isn't one of the agents of symphony 'night-1' \(planner, builder\)"):
            orchestrator.new_conversation("outsider", app="chaos", symphony=night)
        assert not night.sessions_dir.exists()

    def test_one_added_later_works(self, night):
        night.add_agent("outsider")
        assert orchestrator.new_conversation("outsider", app="chaos", symphony=night).session.agent == "outsider"

    def test_another_apps_symphony_is_refused(self, night):
        with pytest.raises(ValueError, match="symphony 'night-1' belongs to the app 'chaos', not 'jewels'"):
            orchestrator.new_conversation("planner", app="jewels", symphony=night)

    def test_its_records_name_the_symphony(self, night, agents_dir, orchestra_dir, fake_tools, monkeypatch):
        write_agent(agents_dir, "echoer", tools=["echo"])
        night.add_agent("echoer")
        use_model(monkeypatch, FakeClient([reply(tool_calls=[call("echo", {"text": "hi"})]), reply("done")]))
        orchestrator.new_conversation("echoer", app="chaos", symphony=night).turn("say hi")
        logged = read_log(orchestra_dir, "chaos")
        assert [r["kind"] for r in logged] == ["chat", "tool", "chat"]
        assert {r["symphony"] for r in logged} == {"night-1"}

    def test_a_session_outside_any_symphony_names_none(self, night, orchestra_dir):
        orchestrator.new_conversation("planner", app="chaos").turn("t")
        assert read_log(orchestra_dir, "chaos")[0]["symphony"] is None

    def test_starts_with_the_symphonys_overview(self, night):
        before = night.overview()  # as it is when the session starts (afterwards it lists the session too)
        conv = orchestrator.new_conversation("planner", app="chaos", symphony=night)
        assert conv.session.messages[0]["content"] == "Plan the night.\n\n" + before
        assert "## The symphony 'night-1'" in conv.session.messages[0]["content"]

    def test_the_overview_is_pinned_and_the_next_session_sees_changes(self, night):
        first = orchestrator.new_conversation("planner", app="chaos", symphony=night)
        (night.content_dir / "plan.md").write_text("build a sock game")
        second = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        assert "- plan.md" not in first.session.messages[0]["content"]  # fixed when it started
        assert "- plan.md" in second.session.messages[0]["content"]
        assert f"- {first.session.id}" in second.session.messages[0]["content"]  # a past session to it
        assert f"- {second.session.id}" not in second.session.messages[0]["content"]  # not itself

    def test_a_session_outside_a_symphony_gets_only_its_prompt(self, night):
        conv = orchestrator.new_conversation("planner", app="chaos")
        assert conv.session.messages[0]["content"] == "Plan the night."

    def test_resumed_by_id_like_any_session(self, night):
        first = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        first.turn("one")
        assert orchestrator.find_session(first.session.id) == night.sessions_dir
        again = orchestrator.resume_conversation(first.session.id)
        assert (again.session.dir, again.session.symphony) == (first.session.dir, "night-1")
        assert again.turn("two").answer == "ok"


class TestSymphonyFolders:
    """A symphony session's file tools see content/, static/, sessions/, scratch/ (step 5b)."""

    @pytest.fixture
    def night(self, agents_dir):
        from orchestra.symphony import Symphony
        write_agent(agents_dir, "builder", tools=["read_file", "write_file"])
        night = Symphony.create("night-1", app="chaos", agents=["builder"], conductor="# Night 1\n")
        (night.static_dir / "rules.md").write_text("never use tabs")
        return night

    def write_call(self, path, text="x"):
        return reply(tool_calls=[call("write_file", {"path": path, "content": text})])

    def test_the_toolset_sees_the_four_folders(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        folders = {f.name: (f.path, f.writable) for f in conv.toolset.context.folders}
        assert folders == {"content": (night.content_dir, True), "static": (night.static_dir, False),
                           "sessions": (night.sessions_dir, False), "scratch": (conv.session.workspace, True)}

    def test_an_agent_changes_content_and_the_next_session_sees_it(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([self.write_call("content/plan.md", "build a sock game"), reply("saved")]))
        orchestrator.new_conversation("builder", app="chaos", symphony=night).turn("write the plan")
        assert (night.content_dir / "plan.md").read_text() == "build a sock game"
        use_model(monkeypatch, FakeClient([]))
        later = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        assert "- plan.md" in later.session.messages[0]["content"]

    def test_static_content_is_refused_and_unchanged(self, night, monkeypatch):
        fake = use_model(monkeypatch, FakeClient([self.write_call("static/rules.md", "tabs are fine"), reply("couldn't")]))
        orchestrator.new_conversation("builder", app="chaos", symphony=night).turn("change the rules")
        assert (night.static_dir / "rules.md").read_text() == "never use tabs"
        tool_result = fake.requests[1]["messages"][-1]
        assert tool_result["role"] == "tool" and "read-only" in tool_result["content"]

    def test_an_agent_can_write_its_scratch(self, night, monkeypatch):
        fake = use_model(monkeypatch, FakeClient([self.write_call("scratch/draft.md", "rough"), reply("ok")]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        conv.turn("draft something")
        assert (conv.session.workspace / "draft.md").read_text() == "rough"
        assert fake.requests[1]["messages"][-1]["content"].startswith("Wrote ")

    def test_a_resumed_session_gets_the_folders_too(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([reply("one")]))
        first = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        first.turn("t")
        use_model(monkeypatch, FakeClient([]))
        again = orchestrator.resume_conversation(first.session.id)
        assert {f.name for f in again.toolset.context.folders} == {"content", "static", "sessions", "scratch"}

    def test_outside_a_symphony_there_are_no_folders(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([]))
        assert orchestrator.new_conversation("builder", app="chaos").toolset.context.folders == ()


class TestEnd:
    """Conversation.end(): a symphony session's scratch is deleted (R28); nothing else is."""

    @pytest.fixture
    def night(self, agents_dir):
        from orchestra.symphony import Symphony
        write_agent(agents_dir, "builder", tools=["write_file"])
        return Symphony.create("night-1", app="chaos", agents=["builder"], conductor="# Night 1\n")

    def test_deletes_the_scratch_and_keeps_the_rest(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([reply(tool_calls=[call("write_file", {"path": "content/plan.md", "content": "p"})]),
                                           reply(tool_calls=[call("write_file", {"path": "scratch/draft.md", "content": "d"})]),
                                           reply("done")]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        conv.turn("plan and draft")
        assert (conv.session.workspace / "draft.md").exists()
        conv.end()
        assert not conv.session.workspace.exists()
        assert (night.content_dir / "plan.md").read_text() == "p"  # content is the symphony's: kept
        assert (conv.session.dir / "messages.jsonl").exists() and conv.session.trace_path.exists()

    def test_deletes_the_shortcuts_its_commands_ran_among(self, night, agents_dir, monkeypatch):
        write_agent(agents_dir, "builder", tools=["bash"])
        (night.content_dir / "plan.md").write_text("the plan\n")
        client = FakeClient([reply(tool_calls=[call("bash", {"command": "cat content/plan.md"})]), reply("done")])
        use_model(monkeypatch, client)
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night, approver=YES)
        conv.turn("read the plan")
        assert conv.session.messages[-2]["content"].startswith("the plan")  # the file tools' path, in a command
        assert sorted(p.name for p in conv.session.folders_dir.iterdir()) == ["content", "scratch", "sessions", "static"]
        conv.end()
        assert not conv.session.folders_dir.exists()
        assert (night.content_dir / "plan.md").exists()  # the shortcut went, not what it pointed to

    def test_an_ended_session_can_be_resumed_with_an_empty_scratch(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([reply("one")]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        conv.turn("t")
        conv.end()
        use_model(monkeypatch, FakeClient([reply(tool_calls=[call("write_file", {"path": "scratch/again.md", "content": "a"})]),
                                           reply("ok")]))
        again = orchestrator.resume_conversation(conv.session.id)
        again.turn("draft again")
        assert (again.session.workspace / "again.md").read_text() == "a"

    def test_ending_twice_is_fine(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        conv.end()
        conv.end()
        assert not conv.session.workspace.exists()

    def test_outside_a_symphony_nothing_is_deleted(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([]))
        conv = orchestrator.new_conversation("builder", app="chaos")
        conv.end()
        assert conv.session.workspace.is_dir()

    def test_a_folder_it_was_given_is_never_deleted(self, night, monkeypatch, tmp_path):
        project = tmp_path / "real-project"
        project.mkdir()
        (project / "keep.txt").write_text("mine")
        use_model(monkeypatch, FakeClient([]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night, workspace=project)
        conv.end()
        assert (project / "keep.txt").read_text() == "mine"


class TestSymphonyLinks:
    """A symphony session's links (step 6b): open_link reads any of them; a folder link is a named folder."""

    @pytest.fixture
    def project_dir(self, tmp_path):
        folder = tmp_path / "jewels"
        (folder / "src").mkdir(parents=True)
        (folder / "src" / "app.py").write_text("print('hi')\n")
        return folder.resolve()

    @pytest.fixture
    def night(self, agents_dir, project_dir, tmp_path):
        from orchestra.links import FILE, FOLDER
        from orchestra.symphony import Symphony
        write_agent(agents_dir, "builder", tools=["read_file", "write_file", "open_link", "bash"])
        (tmp_path / "brief.md").write_text("the brief")
        night = Symphony.create("night-1", app="chaos", agents=["builder"], conductor="# Night 1\n")
        night.add_link("jewels", FOLDER, str(project_dir), writable=True)
        night.add_link("brief", FILE, str(tmp_path / "brief.md"))
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "guide.md").write_text("the guide\n")
        night.add_link("docs", FOLDER, str(tmp_path / "docs"))  # a read-only folder link
        return night

    def conv(self, night, monkeypatch, replies):
        fake = use_model(monkeypatch, FakeClient(replies))
        return orchestrator.new_conversation("builder", app="chaos", symphony=night), fake

    def test_folder_links_are_named_folders(self, night, monkeypatch, project_dir):
        conv, _ = self.conv(night, monkeypatch, [])
        folders = {f.name: (f.path, f.writable) for f in conv.toolset.context.folders}
        assert folders["jewels"] == (project_dir, True) and folders["docs"][1] is False
        assert "brief" not in folders  # a file link opens with open_link only
        assert conv.toolset.context.command_env()["JEWELS"] == str(project_dir)

    def test_an_agent_changes_a_writable_folder_link(self, night, monkeypatch, project_dir):
        conv, _ = self.conv(night, monkeypatch, [reply(tool_calls=[call("write_file", {"path": "jewels/src/app.py", "content": "print('bye')\n"})]),
                                                 reply("done")])
        conv.turn("change the app")
        assert (project_dir / "src" / "app.py").read_text() == "print('bye')\n"

    def test_a_read_only_folder_link_refuses_writes(self, night, monkeypatch, tmp_path):
        conv, fake = self.conv(night, monkeypatch, [reply(tool_calls=[call("write_file", {"path": "docs/guide.md", "content": "x"})]),
                                                    reply("couldn't")])
        conv.turn("change the guide")
        assert "read-only" in fake.requests[1]["messages"][-1]["content"]
        assert (tmp_path / "docs" / "guide.md").read_text() == "the guide\n"

    def test_a_read_only_link_inside_a_writable_one_protects_its_part(self, night, monkeypatch, project_dir):
        # the most specific folder decides: a read-only link to jewels/src keeps src/ safe
        from orchestra.links import FOLDER
        night.add_link("src", FOLDER, str(project_dir / "src"))
        conv, fake = self.conv(night, monkeypatch, [reply(tool_calls=[call("write_file", {"path": "jewels/src/app.py", "content": "x"})]),
                                                    reply("couldn't")])
        conv.turn("change the app")
        assert "src/, which is read-only" in fake.requests[1]["messages"][-1]["content"]
        assert (project_dir / "src" / "app.py").read_text() == "print('hi')\n"

    @pytest.mark.parametrize("name, shown", [("brief", "the brief"), ("jewels", "src/"), ("docs", "guide.md"),
                                             ("nope", "no link 'nope' (links: jewels, brief, docs)")])
    def test_open_link(self, night, monkeypatch, name, shown):
        conv, fake = self.conv(night, monkeypatch, [reply(tool_calls=[call("open_link", {"name": name})]), reply("ok")])
        conv.turn("open it")
        assert shown in fake.requests[1]["messages"][-1]["content"]

    def test_a_kind_this_app_doesnt_provide_is_listed_but_unreadable(self, night, monkeypatch):
        from orchestra.links import LinkKind
        night.add_link("thread", LinkKind("imessage", check=str, read=str), "chat-42")
        conv, fake = self.conv(night, monkeypatch, [reply(tool_calls=[call("open_link", {"name": "thread"})]), reply("ok")])
        conv.turn("open the thread")
        assert "No reader for links of kind 'imessage'" in fake.requests[1]["messages"][-1]["content"]
        assert "thread" not in {f.name for f in conv.toolset.context.folders}

    def test_an_apps_own_kind_is_read_by_its_reader(self, night, agents_dir, monkeypatch):
        from orchestra.links import LinkKind
        thread = LinkKind("imessage", check=str, read=lambda handle: f"recent messages with {handle}")
        night.add_link("thread", thread, "contact-a")
        project = Project.at(agents_dir.parent, extra_link_kinds=[thread])
        fake = use_model(monkeypatch, FakeClient([reply(tool_calls=[call("open_link", {"name": "thread"})]), reply("ok")]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night, project=project)
        conv.turn("read the thread")
        assert fake.requests[1]["messages"][-1]["content"] == "recent messages with contact-a"
        use_model(monkeypatch, FakeClient([reply(tool_calls=[call("open_link", {"name": "thread"})]), reply("ok")]))
        again = orchestrator.resume_conversation(conv.session.id, project=project)  # resuming keeps the app's kinds
        assert again.toolset.context.links[-1].read() == "recent messages with contact-a"

    def test_the_overview_says_how_to_open_them(self, night, monkeypatch):
        conv, _ = self.conv(night, monkeypatch, [])
        assert "Open any of them with open_link" in conv.session.messages[0]["content"]


class TestOneTurnAtATime:
    """R23: a symphony's sessions take turns; a second turn waits for the first."""

    @pytest.fixture
    def night(self, agents_dir):
        from orchestra.symphony import Symphony
        write_agent(agents_dir, "a")
        write_agent(agents_dir, "b")
        return Symphony.create("night-1", app="chaos", agents=["a", "b"], conductor="# Night 1\n")

    def test_a_second_turn_waits_for_the_first(self, night, monkeypatch):
        import threading
        import time
        order, started, release = [], threading.Event(), threading.Event()

        def run_agent(task, session, config, toolset, tracer):
            order.append(f"start {task}")
            if task == "first":
                started.set()
                release.wait(5)
            order.append(f"end {task}")
            return "ok"

        use_model(monkeypatch, FakeClient([]))
        monkeypatch.setattr(orchestrator, "run_agent", run_agent)
        first = orchestrator.new_conversation("a", app="chaos", symphony=night)
        second = orchestrator.new_conversation("b", app="chaos", symphony=night)
        one = threading.Thread(target=first.turn, args=("first",))
        one.start()
        assert started.wait(5)
        two = threading.Thread(target=second.turn, args=("second",))
        two.start()
        time.sleep(0.3)
        assert order == ["start first"]  # the second is waiting
        release.set()
        one.join(5)
        two.join(5)
        assert order == ["start first", "end first", "start second", "end second"]

    def test_the_lock_is_released_when_a_turn_fails(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([ConnectionError("server gone"), reply("ok")]))
        conv = orchestrator.new_conversation("a", app="chaos", symphony=night)
        with pytest.raises(ConnectionError):
            conv.turn("t")
        assert conv.turn("again").answer == "ok"  # would wait forever if the lock were still held

    def test_other_symphonies_and_plain_sessions_dont_wait(self, night, monkeypatch):
        from orchestra.symphony import Symphony
        other = Symphony.create("night-2", app="chaos", agents=["a"], conductor="# Night 2\n")
        use_model(monkeypatch, FakeClient(always(lambda: reply("ok"))))
        with night.turn_lock():  # night-1 is busy
            assert orchestrator.new_conversation("a", app="chaos", symphony=other).turn("t").answer == "ok"
            assert orchestrator.new_conversation("a", app="chaos").turn("t").answer == "ok"


class TestEphemeralSessions:
    """R5 and R25: an ephemeral session records nothing, keeps nothing, and in a symphony changes nothing."""

    @pytest.fixture
    def night(self, agents_dir, tmp_path):
        from orchestra.links import FOLDER
        from orchestra.symphony import Symphony
        write_agent(agents_dir, "builder", tools=["write_file", "read_file"])
        night = Symphony.create("night-1", app="chaos", agents=["builder"], conductor="# Night 1\n")
        (night.content_dir / "plan.md").write_text("the plan")
        (tmp_path / "project").mkdir()
        night.add_link("project", FOLDER, str(tmp_path / "project"), writable=True)
        return night

    def write(self, path):
        return reply(tool_calls=[call("write_file", {"path": path, "content": "changed"})])

    def test_nothing_is_kept_or_recorded(self, night, orchestra_dir, monkeypatch):
        use_model(monkeypatch, FakeClient([reply(tool_calls=[call("read_file", {"path": "content/plan.md"})]), reply("ok")]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night, ephemeral=True)
        assert conv.turn("read the plan").answer == "ok"
        assert not conv.session.dir.is_relative_to(orchestra_dir)  # its folder is outside orchestra
        assert not night.sessions_dir.exists()  # not among the symphony's sessions
        assert not (orchestra_dir / "chaos" / "log").exists()  # no records: neither the call nor the tool run
        assert orchestrator.find_session(conv.session.id) is None  # can't be resumed
        conv.end()
        assert not conv.session.dir.exists()

    def test_later_sessions_never_see_it(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([reply("ok")]))
        orchestrator.new_conversation("builder", app="chaos", symphony=night, ephemeral=True).turn("t")
        use_model(monkeypatch, FakeClient([]))
        later = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        assert "### Its past sessions (oldest first)\n(none yet)" in later.session.messages[0]["content"]

    @pytest.mark.parametrize("path", ["content/plan.md", "content/new.md", "project/x.py"])
    def test_in_a_symphony_it_changes_nothing(self, night, monkeypatch, path):
        fake = use_model(monkeypatch, FakeClient([self.write(path), reply("couldn't")]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night, ephemeral=True)
        conv.turn("change something")
        assert "read-only" in fake.requests[1]["messages"][-1]["content"]
        assert (night.content_dir / "plan.md").read_text() == "the plan" and not (night.content_dir / "new.md").exists()
        assert {f.name for f in conv.toolset.context.folders if f.writable} == {"scratch"}

    def test_its_scratch_is_its_own(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([self.write("scratch/draft.md"), reply("ok")]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night, ephemeral=True)
        conv.turn("draft")
        assert (conv.session.workspace / "draft.md").read_text() == "changed"

    def test_it_is_told_so(self, night, monkeypatch):
        from orchestra.symphony import EPHEMERAL_NOTE
        use_model(monkeypatch, FakeClient([]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night, ephemeral=True)
        assert conv.session.messages[0]["content"].endswith(EPHEMERAL_NOTE)

    def test_removed_when_dropped_even_without_end(self, night, monkeypatch):
        import gc
        use_model(monkeypatch, FakeClient([]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night, ephemeral=True)
        folder = conv.session.dir
        del conv
        gc.collect()
        assert not folder.exists()

    def test_outside_a_symphony_too(self, agents_dir, orchestra_dir, monkeypatch):
        write_agent(agents_dir, "base")
        use_model(monkeypatch, FakeClient([reply("ok")]))
        conv = orchestrator.new_conversation("base", app="jewels", ephemeral=True)
        conv.turn("t")
        assert not orchestra_dir.exists()  # nothing at all under ~/.orchestra
        conv.end()
        assert not conv.session.dir.exists()

    def test_a_kept_sessions_end_doesnt_remove_it(self, night, monkeypatch):
        use_model(monkeypatch, FakeClient([]))
        conv = orchestrator.new_conversation("builder", app="chaos", symphony=night)
        conv.end()
        assert conv.session.dir.exists()
