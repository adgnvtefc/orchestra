"""providers/claude_cli.py: Claude through the `claude` command. No test here runs the real
command: run() is replaced with a scripted one, or COMMAND points at a small script."""

import json
import stat
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from orchestra import chat, orchestrator, providers, records
from orchestra.providers import claude_cli
from orchestra.providers.claude_cli import ClaudeError, NotSupported
from orchestra.symphony import Symphony
from orchestra.tracer import read_turns
from tests.fakes import FakeClient, reply, use_model
from tests.test_orchestrator import YES, agents_dir  # noqa: F401 (agents_dir is a fixture)

ASK = {"model": "claude:sonnet", "messages": [{"role": "user", "content": "What is 2 + 2?"}]}


def started(tools=("WebFetch", "WebSearch"), connectors=()):
    """The command's first event: what it started with."""
    return {"type": "system", "subtype": "init", "model": "claude-sonnet-5-5", "tools": list(tools), "mcp_servers": list(connectors)}


def result(text="4", **changes):
    """The command's last event: the answer and what the call used."""
    return {
        "type": "result", "subtype": "success", "is_error": False, "result": text, "stop_reason": "end_turn",
        "uuid": "abc", "num_turns": 1, "duration_ms": 900, "duration_api_ms": 800, "total_cost_usd": 0.01,
        "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 100, "cacheCreationInputTokens": 30}},
        **changes,
    }


def asks(id, tool, **given):
    """Claude asking for one of its own tools."""
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": id, "name": tool, "input": given}]}}


def gets(id, content, failed=False):
    """That tool's result, as the command reports it back to Claude."""
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": id, "content": content, "is_error": failed}]}}


def printed(*events) -> str:
    return "\n".join(json.dumps(event) for event in events) + "\n"


@pytest.fixture
def claude(monkeypatch):
    """Script the command: claude(events...) sets what the next call prints, and claude.calls
    lists each (command line, prompt) it was run with."""
    def script(*events):
        script.output = printed(*events)
    script.calls = []
    script(started(), result())

    def run(command, prompt, tool_servers=None):
        script.calls.append((command, prompt))
        return script.output
    monkeypatch.setattr(claude_cli, "run", run)
    return script


def option(command: list[str], name: str) -> str:
    """The value that follows a switch on a command line."""
    return command[command.index(name) + 1]


class TestRouting:
    def test_a_claude_model_goes_to_the_command(self, claude):
        assert providers.send(ASK)["content"] == "4"
        assert len(claude.calls) == 1

    def test_any_other_model_goes_to_omlx(self, claude, monkeypatch):
        fake = use_model(monkeypatch, FakeClient([reply("local")]))
        assert providers.send({"model": "Qwen3.8-27B-MLX-8bit", "messages": ASK["messages"]})["content"] == "local"
        assert claude.calls == [] and len(fake.requests) == 1

    def test_handles_only_the_prefix(self):
        assert claude_cli.handles("claude:haiku")
        assert not claude_cli.handles("claude-sonnet-5-5")  # a model name on some other server


class TestCommand:
    def test_the_model_is_what_follows_the_prefix(self, claude):
        claude_cli.send(ASK)
        command, prompt = claude.calls[0]
        assert option(command, "--model") == "sonnet"
        assert prompt == "What is 2 + 2?"  # on standard input, not on the command line
        assert "What is 2 + 2?" not in command

    def test_only_the_web_tools_exist_and_nothing_asks(self, claude):
        claude_cli.send(ASK)
        command, _ = claude.calls[0]
        assert option(command, "--tools") == "WebSearch,WebFetch"
        assert option(command, "--allowedTools") == "WebSearch,WebFetch"
        assert option(command, "--permission-prompts") == "none"

    def test_none_of_this_macs_claude_setup_is_loaded(self, claude):
        claude_cli.send(ASK)
        command, _ = claude.calls[0]
        for switch in ("--print", "--safe-mode", "--disable-slash-commands", "--strict-mcp-config", "--no-session-persistence"):
            assert switch in command
        assert "--mcp-config" not in command  # strict, and none given: no connectors
        assert "--dangerously-skip-permissions" not in command

    def test_system_messages_become_the_system_prompt(self, claude):
        claude_cli.send({"model": "claude:sonnet", "messages": [
            {"role": "system", "content": "Be brief."}, {"role": "system", "content": "Answer in French."},
            {"role": "user", "content": "Hi"}]})
        assert option(claude.calls[0][0], "--system-prompt") == "Be brief.\n\nAnswer in French."

    def test_no_system_message_is_an_empty_system_prompt(self, claude):
        # Still passed: without the switch, Claude Code would use its own prompt about coding.
        claude_cli.send(ASK)
        assert option(claude.calls[0][0], "--system-prompt") == ""

    def test_text_parts_are_joined(self, claude):
        claude_cli.send({"model": "claude:sonnet", "messages": [
            {"role": "user", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}]})
        assert claude.calls[0][1] == "one\ntwo"


class TestConversation:
    TURNS = [{"role": "system", "content": "Be brief."},
             {"role": "user", "content": "My favourite number is 41."},
             {"role": "assistant", "content": "Noted."},
             {"role": "user", "content": [{"type": "text", "text": "And my cat is called Pip."}]},
             {"role": "assistant", "content": "Also noted."},
             {"role": "user", "content": "What is the number plus one?"}]

    def test_earlier_turns_are_written_into_the_prompt_in_order(self, claude):
        claude_cli.send({"model": "claude:sonnet", "messages": self.TURNS})
        command, prompt = claude.calls[0]
        assert prompt == (
            'Below is our conversation so far, oldest first. Each turn is inside a <turn> tag that says who spoke: '
            '"user" is me, "assistant" is you.\n\n'
            '<turn from="user">\nMy favourite number is 41.\n</turn>\n\n'
            '<turn from="assistant">\nNoted.\n</turn>\n\n'
            '<turn from="user">\nAnd my cat is called Pip.\n</turn>\n\n'
            '<turn from="assistant">\nAlso noted.\n</turn>\n\n'
            'That was the conversation so far. Now reply to my newest message:\n\n'
            'What is the number plus one?')
        assert option(command, "--system-prompt") == "Be brief."  # system messages stay out of the prompt

    def test_tools_used_in_earlier_turns_are_written_out_with_what_they_returned(self, claude):
        claude_cli.send({"model": "claude:sonnet", "messages": [
            {"role": "user", "content": "What does the plan say?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "content/plan.md"}'}},
                {"id": "t2", "type": "function", "function": {"name": "open_link", "arguments": '{"name": "bug"}'}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "Step 1: paint it blue."},
            {"role": "tool", "tool_call_id": "t2", "content": "add() subtracts."},
            {"role": "assistant", "content": "Paint it blue."},
            {"role": "tool", "tool_call_id": "t9", "content": "A result whose call isn't in the conversation."},
            {"role": "user", "content": "And then?"}]})
        assert claude.calls[0][1] == (
            'Below is our conversation so far, oldest first. Each turn is inside a <turn> tag that says who spoke: '
            '"user" is me, "assistant" is you. A <used_tool> tag is a tool you used then, with what it returned: '
            'a record, not a way to call one now.\n\n'
            '<turn from="user">\nWhat does the plan say?\n</turn>\n\n'
            '<used_tool name="read_file" input=\'{"path": "content/plan.md"}\'>\nStep 1: paint it blue.\n</used_tool>\n\n'
            '<used_tool name="open_link" input=\'{"name": "bug"}\'>\nadd() subtracts.\n</used_tool>\n\n'
            '<turn from="assistant">\nPaint it blue.\n</turn>\n\n'
            '<used_tool name="unknown" input=\'\'>\nA result whose call isn\'t in the conversation.\n</used_tool>\n\n'
            'That was the conversation so far. Now reply to my newest message:\n\n'
            'And then?')

    def test_an_assistant_message_that_says_something_and_asks_for_a_tool_keeps_both(self, claude):
        # How a local model's turn can look: a conversation begun there can go on with Claude.
        claude_cli.send({"model": "claude:sonnet", "messages": [
            {"role": "user", "content": "List the files"},
            {"role": "assistant", "content": "Let me look.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
            {"role": "user", "content": "Which one is newest?"}]})
        prompt = claude.calls[0][1]
        assert '<turn from="assistant">\nLet me look.\n</turn>\n\n<used_tool name="bash" input=\'{"command": "ls"}\'>\na.txt\n</used_tool>' in prompt

    def test_one_user_message_is_passed_on_as_it_is(self, claude):
        claude_cli.send(ASK)
        assert claude.calls[0][1] == "What is 2 + 2?"

    def test_the_record_holds_the_messages_as_the_app_sent_them(self, claude):
        chat(app="orchestra-test", model="claude:sonnet", messages=self.TURNS)
        (record,) = records.read("orchestra-test")
        assert record["request"]["messages"] == self.TURNS


class TestNotSupported:
    @pytest.mark.parametrize("option_name, value", [("temperature", 0.2), ("max_tokens", 100)])
    def test_options_the_command_has_no_setting_for(self, claude, option_name, value):
        with pytest.raises(NotSupported, match=option_name):
            claude_cli.send({**ASK, option_name: value})
        assert claude.calls == []  # refused before anything is run

    @pytest.mark.parametrize("messages", [
        [],
        [{"role": "system", "content": "Only a system message."}],
        [{"role": "assistant", "content": "Not from a user"}],
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
    ])
    def test_a_conversation_that_doesnt_end_with_the_user(self, claude, messages):
        with pytest.raises(NotSupported, match="last message must be from the user"):
            claude_cli.send({"model": "claude:sonnet", "messages": messages})
        assert claude.calls == []

    def test_a_conversation_with_some_other_role_in_it(self, claude):
        with pytest.raises(NotSupported, match="user, assistant and tool messages only, not 'developer'"):
            claude_cli.send({"model": "claude:sonnet", "messages": [
                {"role": "user", "content": "Hi"}, {"role": "developer", "content": "Some other role"}, {"role": "user", "content": "Again"}]})
        assert claude.calls == []

    @pytest.mark.parametrize("content", [
        [{"type": "text", "text": "Look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
        None,
    ])
    def test_anything_but_text(self, claude, content):
        with pytest.raises(NotSupported, match="text only"):
            claude_cli.send({"model": "claude:sonnet", "messages": [{"role": "user", "content": content}]})

    def test_it_is_a_claude_error(self):
        assert issubclass(NotSupported, ClaudeError)


class TestAnswer:
    def test_the_same_dict_as_omlx(self, claude):
        answer = claude_cli.send(ASK)
        assert answer["content"] == "4"
        assert answer["reasoning"] is None and answer["tool_calls"] == []
        assert answer["finish_reason"] == "stop"
        assert answer["model"] == "claude-sonnet-5-5"

    def test_usage_counts_everything_read_and_what_was_cached(self, claude):
        assert claude_cli.send(ASK)["usage"] == {"prompt": 140, "completion": 5, "cached": 100}

    def test_usage_adds_up_every_model_the_call_used(self, claude):
        # A search's own model calls show up as usage too, sometimes under another model.
        claude(started(), result(modelUsage={
            "claude-sonnet-5-5": {"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 100, "cacheCreationInputTokens": 30},
            "claude-haiku-5-5": {"inputTokens": 1000, "outputTokens": 50}}))
        assert claude_cli.send(ASK)["usage"] == {"prompt": 1140, "completion": 55, "cached": 100}

    def test_no_usage_reported_is_zero(self, claude):
        event = result()
        del event["modelUsage"]
        claude(started(), event)
        assert claude_cli.send(ASK)["usage"] == {"prompt": 0, "completion": 0, "cached": 0}

    def test_claudes_own_account_is_kept(self, claude):
        server = claude_cli.send(ASK)["server_usage"]
        assert server["total_cost_usd"] == 0.01 and server["num_turns"] == 1
        assert "claude-sonnet-5-5" in server["modelUsage"]

    @pytest.mark.parametrize("stop_reason, finish_reason", [("end_turn", "stop"), ("stop_sequence", "stop"), ("max_tokens", "length"), ("refusal", "refusal")])
    def test_why_it_stopped(self, claude, stop_reason, finish_reason):
        claude(started(), result(stop_reason=stop_reason))
        assert claude_cli.send(ASK)["finish_reason"] == finish_reason

    def test_raw_is_shaped_for_an_openai_client(self, claude):
        raw = claude_cli.send(ASK)["raw"]
        assert raw["object"] == "chat.completion" and raw["id"] == "chatcmpl-abc"
        assert raw["choices"] == [{"index": 0, "message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}]
        assert raw["usage"] == {"prompt_tokens": 140, "completion_tokens": 5, "total_tokens": 145, "prompt_tokens_details": {"cached_tokens": 100}}

    def test_other_events_are_ignored(self, claude):
        claude(started(), {"type": "rate_limit_event"}, {"type": "assistant", "message": {"content": []}}, result())
        assert claude_cli.send(ASK)["content"] == "4"


class TestRan:
    """What Claude ran by itself during the call: its searches and the pages it opened."""

    def test_nothing_ran(self, claude):
        assert claude_cli.send(ASK)["ran"] == []

    def test_each_tool_with_what_it_was_given_and_got_back_in_order(self, claude):
        claude(started(),
               asks("t1", "WebSearch", query="newest python"), gets("t1", "Links: python.org"),
               asks("t2", "WebFetch", url="https://python.org", prompt="Which version?"), gets("t2", "3.15"),
               result("3.15"))
        answer = claude_cli.send(ASK)
        assert answer["ran"] == [
            {"id": "t1", "tool": "WebSearch", "ran_by": "claude", "input": {"query": "newest python"}, "result": "Links: python.org", "failed": False},
            {"id": "t2", "tool": "WebFetch", "ran_by": "claude", "input": {"url": "https://python.org", "prompt": "Which version?"}, "result": "3.15", "failed": False}]
        assert answer["tool_calls"] == []  # they aren't for orchestra to run

    def test_two_asked_for_at_once(self, claude):
        both = {"type": "assistant", "message": {"content": [
            {"type": "text", "text": "Looking both up."},
            {"type": "tool_use", "id": "t1", "name": "WebSearch", "input": {"query": "a"}},
            {"type": "tool_use", "id": "t2", "name": "WebSearch", "input": {"query": "b"}}]}}
        claude(started(), both, gets("t2", "about b"), gets("t1", "about a"), result())
        assert [(ran["input"]["query"], ran["result"]) for ran in claude_cli.send(ASK)["ran"]] == [("a", "about a"), ("b", "about b")]

    def test_a_tool_that_failed(self, claude):
        claude(started(), asks("t1", "WebFetch", url="https://nowhere.invalid"), gets("t1", "Could not resolve host", failed=True), result())
        assert claude_cli.send(ASK)["ran"] == [
            {"id": "t1", "tool": "WebFetch", "ran_by": "claude", "input": {"url": "https://nowhere.invalid"}, "result": "Could not resolve host", "failed": True}]

    def test_a_result_that_never_arrived(self, claude):
        claude(started(), asks("t1", "WebSearch", query="a"), result())
        assert claude_cli.send(ASK)["ran"] == [{"id": "t1", "tool": "WebSearch", "ran_by": "claude", "input": {"query": "a"}, "result": None, "failed": False}]

    def test_a_result_in_text_parts_is_joined(self, claude):
        claude(started(), asks("t1", "WebSearch", query="a"), gets("t1", [{"type": "text", "text": "found"}, {"type": "text", "text": "more"}]), result())
        assert claude_cli.send(ASK)["ran"][0]["result"] == "found\nmore"

    @pytest.mark.parametrize("content", [[{"type": "image", "data": "AAAA"}], [], {"odd": 1}])
    def test_any_other_result_is_kept_as_json(self, claude, content):
        claude(started(), asks("t1", "WebSearch", query="a"), gets("t1", content), result())
        assert claude_cli.send(ASK)["ran"][0]["result"] == json.dumps(content)

    def test_a_result_for_something_never_asked_is_ignored(self, claude):
        claude(started(), gets("t9", "stray"), {"type": "user", "message": {"content": "plain text"}}, result())
        assert claude_cli.send(ASK)["ran"] == []


READ = {"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
OURS = "mcp__orchestra__read_file"  # read_file, as the command names a tool that came from orchestra's tool server
SERVED = [{"name": "orchestra", "status": "connected"}]


class TestTools:
    """A request with the caller's tools: served to the command for the length of the call."""

    WITH_TOOLS = {**ASK, "tools": [READ]}

    def test_without_a_way_to_run_them_they_are_refused(self, claude):
        with pytest.raises(NotSupported, match="only from a caller that runs them"):
            claude_cli.send(self.WITH_TOOLS)
        assert claude.calls == []

    def test_the_command_gets_the_callers_tools_and_no_others(self, claude):
        claude(started(tools=[OURS], connectors=SERVED), result())
        claude_cli.send(self.WITH_TOOLS, run_tool=lambda call: "unused")
        command, _ = claude.calls[0]
        assert option(command, "--tools") == ""  # none of Claude Code's own: not even the web ones
        assert option(command, "--allowedTools") == OURS
        assert option(command, "--permission-prompts") == "none"
        assert option(command, "--setting-sources") == "" and "--safe-mode" not in command  # --safe-mode would switch the tool server off
        assert "--strict-mcp-config" in command and "--dangerously-skip-permissions" not in command

    def test_the_command_is_pointed_at_a_live_tool_server_that_runs_the_callers_function(self, monkeypatch):
        # run() is given the server's config while the server is up: here a stand-in for the
        # command calls the tool over HTTP, as Claude Code would, in the middle of the call.
        asked = []

        def run(command, prompt, tool_servers=None):
            entry = tool_servers["mcpServers"]["orchestra"]
            request = urllib.request.Request(entry["url"], headers=entry["headers"], method="POST", data=json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "content/plan.md"}}}).encode())
            with urllib.request.urlopen(request, timeout=10) as response:
                got = json.load(response)["result"]["content"][0]["text"]
            return printed(started(tools=[OURS], connectors=SERVED), asks("t1", OURS, path="content/plan.md"), gets("t1", got), result("It says hello."))
        monkeypatch.setattr(claude_cli, "run", run)

        def run_tool(call):
            asked.append(call)
            return "hello from the plan"
        answer = claude_cli.send(self.WITH_TOOLS, run_tool=run_tool)
        assert answer["content"] == "It says hello."
        assert [(call["function"]["name"], call["function"]["arguments"]) for call in asked] == [("read_file", '{"path": "content/plan.md"}')]
        assert answer["ran"] == [{"id": "t1", "tool": "read_file", "ran_by": "orchestra", "input": {"path": "content/plan.md"},
                                  "result": "hello from the plan", "failed": False}]
        assert answer["tool_calls"] == []  # already run: nothing is left for the caller

    def test_the_tool_server_is_gone_when_the_call_is_over(self, monkeypatch):
        seen = {}

        def run(command, prompt, tool_servers=None):
            seen["url"] = tool_servers["mcpServers"]["orchestra"]["url"]
            return printed(started(tools=[OURS], connectors=SERVED), result())
        monkeypatch.setattr(claude_cli, "run", run)
        claude_cli.send(self.WITH_TOOLS, run_tool=lambda call: "unused")
        with pytest.raises(urllib.error.URLError):
            urllib.request.urlopen(seen["url"], timeout=2)

    def test_the_web_tools_come_with_them_only_if_asked(self, claude):
        claude(started(tools=[OURS, "WebSearch", "WebFetch"], connectors=SERVED), result())
        claude_cli.send({**self.WITH_TOOLS, "web": True}, run_tool=lambda call: "unused")
        command, _ = claude.calls[0]
        assert option(command, "--tools") == "WebSearch,WebFetch"
        assert option(command, "--allowedTools") == f"WebSearch,WebFetch,{OURS}"

    @pytest.mark.parametrize("web", ["yes", 1, None])
    def test_web_is_true_or_false(self, claude, web):
        with pytest.raises(NotSupported, match="`web` is true or false"):
            claude_cli.send({**ASK, "web": web})
        assert claude.calls == []

    def test_a_plain_call_can_go_without_the_web(self, claude):
        claude(started(tools=[]), result())
        claude_cli.send({**ASK, "web": False})
        command, _ = claude.calls[0]
        assert option(command, "--tools") == "" and "--allowedTools" not in command and "--safe-mode" in command

    def test_starting_without_the_callers_tools_throws_the_answer_away(self, claude):
        claude(started(tools=[], connectors=SERVED), result())  # the tool server didn't connect
        with pytest.raises(ClaudeError, match=r"without the caller's tools \(\['mcp__orchestra__read_file'\]\)"):
            claude_cli.send(self.WITH_TOOLS, run_tool=lambda call: "unused")

    def test_starting_with_the_web_tools_when_they_werent_asked_for(self, claude):
        claude(started(tools=[OURS, "WebSearch"], connectors=SERVED), result())
        with pytest.raises(ClaudeError, match=r"\['WebSearch'\]"):
            claude_cli.send(self.WITH_TOOLS, run_tool=lambda call: "unused")

    @pytest.mark.parametrize("connectors", [[], [{"name": "orchestra"}, {"name": "gmail"}], [{"name": "gmail"}]])
    def test_starting_with_any_other_tool_servers(self, claude, connectors):
        claude(started(tools=[OURS], connectors=connectors), result())
        with pytest.raises(ClaudeError, match="tool servers"):
            claude_cli.send(self.WITH_TOOLS, run_tool=lambda call: "unused")

    def test_a_plain_call_must_have_no_tool_server_at_all(self, claude):
        claude(started(connectors=SERVED), result())
        with pytest.raises(ClaudeError, match="tool servers"):
            claude_cli.send(ASK)


class TestFailures:
    def test_an_error_the_command_reports(self, claude):
        claude(started(), result("Failed to authenticate: run `claude auth login`", is_error=True))
        with pytest.raises(ClaudeError, match="claude auth login"):
            claude_cli.send(ASK)

    def test_an_error_with_no_text_names_its_kind(self, claude):
        claude(started(), result(None, is_error=True, subtype="error_during_execution"))
        with pytest.raises(ClaudeError, match="error_during_execution"):
            claude_cli.send(ASK)

    @pytest.mark.parametrize("events", [[started()], [result()], []])
    def test_stopping_without_a_result(self, claude, events):
        claude(*events)
        with pytest.raises(ClaudeError, match="without a result"):
            claude_cli.send(ASK)

    def test_output_that_isnt_json(self, claude):
        claude.output = "Segmentation fault\n"
        with pytest.raises(ClaudeError, match="isn't JSON"):
            claude_cli.send(ASK)

    def test_starting_with_another_tool_throws_the_answer_away(self, claude):
        claude(started(tools=["WebSearch", "Bash", "Edit"]), result())
        with pytest.raises(ClaudeError, match=r"\['Bash', 'Edit'\]"):
            claude_cli.send(ASK)

    def test_starting_with_a_connector_throws_the_answer_away(self, claude):
        claude(started(connectors=[{"name": "gmail", "status": "connected"}]), result())
        with pytest.raises(ClaudeError, match="gmail"):
            claude_cli.send(ASK)

    def test_starting_with_fewer_tools_is_fine(self, claude):
        claude(started(tools=["WebSearch"]), result())
        assert claude_cli.send(ASK)["content"] == "4"


def script(tmp_path, monkeypatch, body: str):
    """Put a shell script where the `claude` command is looked for."""
    path = tmp_path / "fake-claude"
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(claude_cli, "COMMAND", str(path))
    return path


class TestRun:
    """run() itself, against small shell scripts standing in for the command."""

    def test_the_prompt_arrives_on_standard_input(self, tmp_path, monkeypatch):
        script(tmp_path, monkeypatch, 'printf "got: "; cat\n')
        assert claude_cli.run([claude_cli.COMMAND], "hello") == "got: hello"

    def test_it_runs_in_an_empty_folder_that_is_removed(self, tmp_path, monkeypatch):
        script(tmp_path, monkeypatch, 'pwd; ls -A | wc -l\n')
        folder, files = claude_cli.run([claude_cli.COMMAND], "").split()
        assert "orchestra-claude-" in folder and files == "0"
        assert not Path(folder).exists()

    def test_claude_codes_own_variables_are_not_passed_on(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "from-the-session-this-runs-in")
        monkeypatch.setenv("CLAUDECODE", "1")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key-that-would-be-billed")
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "the-sign-in-for-always-on-programs")
        monkeypatch.setenv("SOMETHING_ELSE", "kept")
        script(tmp_path, monkeypatch, 'env\n')
        names = {line.split("=")[0] for line in claude_cli.run([claude_cli.COMMAND], "").splitlines()}
        assert {"CLAUDE_CODE_OAUTH_TOKEN", "SOMETHING_ELSE", "PATH"} <= names
        assert not {"CLAUDE_CODE_SESSION_ID", "CLAUDECODE", "ANTHROPIC_API_KEY"} & names

    def test_not_installed(self, monkeypatch):
        with pytest.raises(ClaudeError, match="isn't installed"):  # conftest's COMMAND doesn't exist
            claude_cli.run([claude_cli.COMMAND], "hello")

    def test_too_slow_is_stopped(self, tmp_path, monkeypatch):
        script(tmp_path, monkeypatch, 'exec sleep 30\n')
        monkeypatch.setattr(claude_cli, "TIMEOUT", 0.2)
        with pytest.raises(ClaudeError, match="took longer than 0.2 seconds"):
            claude_cli.run([claude_cli.COMMAND], "hello")

    def test_printing_nothing_reports_the_exit_code_and_error_output(self, tmp_path, monkeypatch):
        script(tmp_path, monkeypatch, 'echo "unknown option" >&2; exit 3\n')
        with pytest.raises(ClaudeError, match=r"exit code 3\): unknown option"):
            claude_cli.run([claude_cli.COMMAND], "hello")

    def test_tool_servers_go_in_a_file_only_this_user_can_read_not_on_the_command_line(self, tmp_path, monkeypatch):
        # The script prints its arguments, then the file's permissions and contents.
        script(tmp_path, monkeypatch, 'echo "$@"; for last; do :; done; stat -f "%Lp" "$last"; cat "$last"\n')
        config = {"mcpServers": {"orchestra": {"type": "http", "url": "http://127.0.0.1:1/mcp", "headers": {"Authorization": "Bearer s3cret"}}}}
        arguments, permissions, contents = claude_cli.run([claude_cli.COMMAND, "--print"], "", config).splitlines()
        assert "s3cret" not in arguments and arguments.startswith("--print --mcp-config ") and arguments.endswith("/tool-servers.json")
        assert permissions == "600" and json.loads(contents) == config
        assert not Path(arguments.split()[-1]).exists()  # removed with the folder

    def test_a_whole_call_through_a_script(self, tmp_path, monkeypatch):
        (tmp_path / "out.jsonl").write_text(printed(started(), result("from the script")))
        script(tmp_path, monkeypatch, f'cat > /dev/null; cat "{tmp_path}/out.jsonl"\n')
        assert claude_cli.send(ASK)["content"] == "from the script"


class TestChat:
    """chat() with a Claude model: recorded like any other call."""

    def test_the_call_is_recorded(self, claude):
        answer = chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"], metadata={"why": "test"})
        assert answer.content == "4" and answer.model == "claude-sonnet-5-5"
        (record,) = records.read("orchestra-test")
        assert record["id"] == answer.id
        assert record["request"] == ASK  # what the app asked for, "claude:sonnet" included
        assert record["response"]["content"] == "4" and record["response"]["model"] == "claude-sonnet-5-5"
        assert record["usage"]["prompt"] == 140 and record["usage"]["server"]["total_cost_usd"] == 0.01
        assert record["metadata"] == {"why": "test"}

    def test_what_claude_ran_is_on_the_reply_and_in_the_record(self, claude):
        claude(started(), asks("t1", "WebSearch", query="newest python"), gets("t1", "Links: python.org"), result("3.15"))
        answer = chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"])
        ran = [{"id": "t1", "tool": "WebSearch", "ran_by": "claude", "input": {"query": "newest python"}, "result": "Links: python.org", "failed": False}]
        assert answer.ran == ran and answer.tool_calls == []
        (record,) = records.read("orchestra-test")
        assert record["response"]["ran"] == ran
        assert [r["kind"] for r in records.read("orchestra-test")] == ["chat"]  # orchestra ran nothing, so no "tool" records

    def test_reply_messages_put_what_ran_before_the_answer(self, claude):
        claude(started(), asks("t1", "WebSearch", query="newest python"), gets("t1", "Links: python.org"),
               asks("t2", "WebFetch", url="https://python.org"), result("3.15"))  # the second never got its result
        answer = chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"])
        assert answer.messages == [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "WebSearch", "arguments": '{"query": "newest python"}'}},
                {"id": "t2", "type": "function", "function": {"name": "WebFetch", "arguments": '{"url": "https://python.org"}'}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "Links: python.org"},
            {"role": "tool", "tool_call_id": "t2", "content": ""},
            {"role": "assistant", "content": "3.15"}]

    def test_reply_messages_is_the_one_message_when_nothing_ran(self, claude):
        answer = chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"])
        assert answer.messages == [answer.message] == [{"role": "assistant", "content": "4"}]

    def test_a_call_that_ran_nothing_has_no_such_key(self, claude):
        chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"])
        (record,) = records.read("orchestra-test")
        assert "ran" not in record["response"]

    def test_run_tool_is_given_each_call_and_this_calls_record_id(self, monkeypatch):
        def run(command, prompt, tool_servers=None):
            entry = tool_servers["mcpServers"]["orchestra"]
            urllib.request.urlopen(urllib.request.Request(entry["url"], headers=entry["headers"], method="POST", data=json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "a.txt"},
                                                                              "_meta": {"claudecode/toolUseId": "t1"}}}).encode()), timeout=10).close()
            return printed(started(tools=[OURS], connectors=SERVED), asks("t1", OURS, path="a.txt"), gets("t1", "A"), result("A"))
        monkeypatch.setattr(claude_cli, "run", run)
        seen = []
        answer = chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"], tools=[READ],
                      run_tool=lambda call, parent: seen.append((call, parent)) or "A")
        assert seen == [({"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}, answer.id)]
        (record,) = records.read("orchestra-test")
        assert record["request"]["tools"] == [READ] and "web" not in record["request"]
        assert record["response"]["ran"] == answer.ran == [
            {"id": "t1", "tool": "read_file", "ran_by": "orchestra", "input": {"path": "a.txt"}, "result": "A", "failed": False}]

    def test_an_ephemeral_calls_run_tool_gets_no_record_id(self, monkeypatch):
        def run(command, prompt, tool_servers=None):
            entry = tool_servers["mcpServers"]["orchestra"]
            urllib.request.urlopen(urllib.request.Request(entry["url"], headers=entry["headers"], method="POST", data=json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_file", "arguments": {}}}).encode()), timeout=10).close()
            return printed(started(tools=[OURS], connectors=SERVED), result())
        monkeypatch.setattr(claude_cli, "run", run)
        parents = []
        chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"], tools=[READ], ephemeral=True,
             run_tool=lambda call, parent: parents.append(parent) or "A")
        assert parents == [None]

    def test_web_is_recorded_when_it_was_said(self, claude):
        claude(started(tools=[]), result())
        chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"], web=False)
        (record,) = records.read("orchestra-test")
        assert record["request"] == {**ASK, "web": False}

    def test_web_with_a_local_model_is_refused_and_recorded(self, claude, monkeypatch):
        fake = use_model(monkeypatch, FakeClient([reply("unused")]))
        with pytest.raises(ValueError, match="`web` is for Claude"):
            chat(app="orchestra-test", model="Qwen3.8-27B-MLX-8bit", messages=ASK["messages"], web=True)
        assert fake.requests == []
        (record,) = records.read("orchestra-test")
        assert record["error"].startswith("ValueError: `web` is for Claude")

    def test_run_tool_with_a_local_model_is_not_used(self, monkeypatch):
        use_model(monkeypatch, FakeClient([reply("local")]))
        answer = chat(app="orchestra-test", model="Qwen3.8-27B-MLX-8bit", messages=ASK["messages"], tools=[READ],
                      run_tool=lambda call, parent: pytest.fail("a local model's tools are run by the caller, afterwards"))
        assert answer.content == "local" and answer.ran == []

    def test_a_refused_request_is_recorded_with_its_error(self, claude):
        with pytest.raises(NotSupported):
            chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"], temperature=0.5)
        (record,) = records.read("orchestra-test")
        assert record["error"].startswith("NotSupported: a Claude call can't take `temperature`")

    def test_ephemeral_keeps_nothing(self, claude):
        answer = chat(app="orchestra-test", model="claude:sonnet", messages=ASK["messages"], ephemeral=True)
        assert answer.content == "4" and answer.id is None
        assert list(records.read("orchestra-test")) == []


def calling(*calls, answer="done"):
    """A stand-in for claude_cli.run that behaves as the command does when Claude uses the
    caller's tools: it calls each (id, tool, arguments) on the tool server it's pointed at, over
    HTTP, then prints the events of such a call. Says it started with the tools it was allowed."""
    def run(command, prompt, tool_servers=None):
        run.commands.append(command)
        run.prompts.append(prompt)
        entry = tool_servers["mcpServers"]["orchestra"]
        events = [started(tools=option(command, "--allowedTools").split(","), connectors=SERVED)]
        for id, tool, arguments in calls:
            request = urllib.request.Request(entry["url"], headers=entry["headers"], method="POST", data=json.dumps(
                {"jsonrpc": "2.0", "id": id, "method": "tools/call",
                 "params": {"name": tool, "arguments": arguments, "_meta": {"claudecode/toolUseId": id}}}).encode())
            with urllib.request.urlopen(request, timeout=10) as response:
                got = json.load(response)["result"]["content"][0]["text"]
            events += [asks(id, "mcp__orchestra__" + tool, **arguments), gets(id, got)]
        return printed(*events, result(answer))
    run.commands, run.prompts = [], []
    return run


def claude_agent(directory, name, tools, extra=""):
    listed = "".join(f"  - {tool}\n" for tool in tools)
    (directory / f"{name}.md").write_text(
        f"---\nmodel: claude:haiku\ntemperature: null\nmax_steps: 3\ntools:\n{listed}environment: none\n{extra}---\nBe brief.\n")


class TestSymphonySession:
    """A symphony session whose agent runs on Claude: Claude calls orchestra's tools during its
    one model call, and each runs under the symphony's rules and is recorded, as for a local agent."""

    @pytest.fixture
    def project(self, agents_dir, tmp_path, monkeypatch):  # noqa: F811 (agents_dir is the fixture)
        claude_agent(agents_dir, "reader", ["read_file", "open_link"])
        script(tmp_path, monkeypatch, "exit 0\n")  # the command is "installed"
        monkeypatch.delenv("OMLX_API_KEY", raising=False)  # the local server isn't needed
        symphony = Symphony.create("project-x", app="orchestra-test", agents=["reader"], conductor="# Project X\nRead the plan first.\n")
        (symphony.content_dir / "plan.md").write_text("Step 1: paint it blue.\n")
        return symphony

    def turn(self, project, monkeypatch, *calls, answer="done", ephemeral=False):
        run = calling(*calls, answer=answer)
        monkeypatch.setattr(claude_cli, "run", run)
        conversation = orchestrator.new_conversation("reader", app="orchestra-test", symphony=project, ephemeral=ephemeral)
        return conversation, conversation.turn("What does the plan say?"), run

    def test_claude_reads_the_symphony_through_orchestras_tool(self, project, monkeypatch):
        conversation, turn, run = self.turn(project, monkeypatch, ("t1", "read_file", {"path": "content/plan.md"}), answer="Paint it blue.")
        assert turn.answer == "Paint it blue."
        assert option(run.commands[0], "--allowedTools") == "mcp__orchestra__read_file,mcp__orchestra__open_link"
        assert option(run.commands[0], "--tools") == ""  # no web tools: the agent's file didn't ask for them
        assert "# Project X" in option(run.commands[0], "--system-prompt")  # CONDUCTOR.md, as for any symphony session
        tool, model = records.read("orchestra-test")  # the tool ran, and was saved, while the model call was still going
        assert (tool["kind"], model["kind"]) == ("tool", "chat")
        assert tool["parent"] == model["id"] and tool["tool_call_id"] == "t1"
        assert tool["result"] == "Step 1: paint it blue.\n" and tool["approval"] == "auto-allow"
        assert tool["session"] == model["session"] == conversation.session.id and tool["symphony"] == model["symphony"] == "project-x"
        assert model["response"]["ran"] == [{"id": "t1", "tool": "read_file", "ran_by": "orchestra", "input": {"path": "content/plan.md"},
                                             "result": "Step 1: paint it blue.\n", "failed": False}]
        assert records.tool_call(tool, model) == {"name": "read_file", "arguments": '{"path": "content/plan.md"}'}

    def test_the_turn_is_one_step_with_its_tool_runs_before_the_model_call(self, project, monkeypatch):
        conversation, turn, _ = self.turn(project, monkeypatch, ("t1", "read_file", {"path": "content/plan.md"}),
                                          ("t2", "read_file", {"path": "content/CONDUCTOR.md"}))
        assert (turn.summary["steps"], turn.summary["tool_calls"], turn.summary["outcome"]) == (1, 2, "answered")
        (traced,) = read_turns(conversation.session.trace_path)
        assert [step["kind"] for step in traced["steps"]] == ["tool_run", "tool_run", "model_call"]
        assert [message["role"] for message in conversation.session.messages] == ["system", "user", "assistant", "tool", "tool", "assistant"]

    def test_a_tool_the_agent_wasnt_given_doesnt_run(self, project, monkeypatch):
        # Claude is only offered the agent's tools; even a call that got through for another would hit the same wall.
        _, _, _ = self.turn(project, monkeypatch, ("t1", "write_file", {"path": "content/plan.md", "content": "red"}))
        tool, _ = records.read("orchestra-test")
        assert tool["result"].startswith("Error: unknown tool 'write_file'") and tool["approval"] is None
        assert (project.content_dir / "plan.md").read_text() == "Step 1: paint it blue.\n"

    def test_the_symphonys_folder_rules_apply(self, project, agents_dir, monkeypatch):  # noqa: F811
        claude_agent(agents_dir, "writer", ["read_file", "write_file"])
        project.add_agent("writer")
        monkeypatch.setattr(claude_cli, "run", calling(("t1", "write_file", {"path": "static/rules.md", "content": "none"}),
                                                       ("t2", "write_file", {"path": "content/notes.md", "content": "seen"})))
        orchestrator.new_conversation("writer", app="orchestra-test", symphony=project, approver=YES).turn("Write.")
        refused, allowed, _ = records.read("orchestra-test")
        assert "read-only" in refused["result"] and not (project.static_dir / "rules.md").exists()  # static/ is read-only to agents
        assert (project.content_dir / "notes.md").read_text() == "seen"  # an agent whose file lists write_file can write content/

    def test_an_ephemeral_session_records_nothing_and_its_tools_get_no_parent(self, project, monkeypatch):
        _, turn, _ = self.turn(project, monkeypatch, ("t1", "read_file", {"path": "content/plan.md"}), answer="Blue.", ephemeral=True)
        assert turn.answer == "Blue." and list(records.read("orchestra-test")) == []

    def test_web_search_is_a_line_in_the_agents_file(self, project, agents_dir, monkeypatch):  # noqa: F811
        claude_agent(agents_dir, "researcher", ["read_file"], extra="web: true\n")
        project.add_agent("researcher")
        run = calling()
        monkeypatch.setattr(claude_cli, "run", run)
        orchestrator.new_conversation("researcher", app="orchestra-test", symphony=project).turn("Look it up.")
        assert option(run.commands[0], "--tools") == "WebSearch,WebFetch"
        assert option(run.commands[0], "--allowedTools") == "WebSearch,WebFetch,mcp__orchestra__read_file"
        (model,) = records.read("orchestra-test")
        assert model["request"]["web"] is True

    def test_a_second_turn_is_shown_what_the_first_read_and_said(self, project, monkeypatch):
        conversation, _, run = self.turn(project, monkeypatch, ("t1", "read_file", {"path": "content/plan.md"}), answer="Paint it blue.")
        assert list(conversation.session.messages[1:]) == [
            {"role": "user", "content": "What does the plan say?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "content/plan.md"}'}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "Step 1: paint it blue.\n"},
            {"role": "assistant", "content": "Paint it blue."}]  # saved in the shape a local agent's turn has
        conversation.turn("And then?")
        assert ('<used_tool name="read_file" input=\'{"path": "content/plan.md"}\'>\nStep 1: paint it blue.\n\n</used_tool>\n\n'
                '<turn from="assistant">\nPaint it blue.\n</turn>') in run.prompts[1]
        assert run.prompts[1].endswith("And then?")


class TestCheck:
    """providers.check(model): can calls to this model go out at all?"""

    def test_a_claude_model_needs_the_command_not_the_local_key(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        with pytest.raises(ClaudeError, match="isn't installed"):  # conftest's COMMAND doesn't exist
            providers.check("claude:sonnet")
        script(tmp_path, monkeypatch, "exit 0\n")
        providers.check("claude:sonnet")  # installed: fine, and no local key was needed

    def test_any_other_model_needs_the_local_key(self, monkeypatch):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        with pytest.raises(providers.MissingAPIKey):
            providers.check("Qwen3.8-27B-MLX-8bit")


class TestSession:
    """An agent with no tools of its own can run on Claude: each turn is one chat() call."""

    def test_two_turns(self, agents_dir, claude, tmp_path, monkeypatch):
        (agents_dir / "talker.md").write_text("---\nmodel: claude:haiku\ntemperature: null\nmax_steps: 3\ntools: []\nenvironment: none\n---\nBe brief.\n")
        script(tmp_path, monkeypatch, "exit 0\n")  # the command is "installed"; run() is still the scripted one
        monkeypatch.delenv("OMLX_API_KEY", raising=False)  # the local server isn't needed at all
        conversation = orchestrator.new_conversation("talker", app="orchestra-test")
        claude(started(), result("Noted."))
        assert conversation.turn("My favourite number is 41.").answer == "Noted."
        claude(started(), result("42"))
        assert conversation.turn("What is it plus one?").answer == "42"
        (_, first), (command, second) = claude.calls
        assert first == "My favourite number is 41."
        assert '<turn from="assistant">\nNoted.\n</turn>' in second and second.endswith("What is it plus one?")
        assert "Be brief." in option(command, "--system-prompt")
        assert [record["session"] for record in records.read("orchestra-test")] == [conversation.session.id] * 2

    def test_an_agent_with_tools_reads_its_workspace(self, agents_dir, tmp_path, monkeypatch):
        claude_agent(agents_dir, "worker", ["read_file"])
        script(tmp_path, monkeypatch, "exit 0\n")
        monkeypatch.setattr(claude_cli, "run", calling(("t1", "read_file", {"path": "a.txt"}), answer="It says A."))
        conversation = orchestrator.new_conversation("worker", app="orchestra-test")
        (conversation.session.workspace / "a.txt").write_text("A")
        assert conversation.turn("Read a.txt").answer == "It says A."
        tool, _ = records.read("orchestra-test")
        assert tool["result"] == "A"
