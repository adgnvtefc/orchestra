"""Claude, through the `claude` command (Claude Code) installed on this Mac.

A request whose model starts with "claude:" comes here: "claude:sonnet" runs
`claude --model sonnet` once, as a separate program, and reads what it prints.
It uses the Claude sign-in the command already has (`claude auth login`), so calls
count against that plan. Nothing here is local: the prompt goes to Anthropic.

Three ways this differs from oMLX, the local server:

  Claude can't change anything by itself. The command is started with only two tools of
  its own, web search and opening a web page (TOOLS), in an empty temporary folder, with
  none of your Claude Code settings, connectors, skills or hooks (see command()). After each
  call, send() checks the tools the command says it started with, and fails if there were
  others.

  Claude runs its tools itself. With oMLX the model asks for a tool and orchestra runs it;
  here a search happens inside the one call, and what comes back is the final answer, plus
  a list of what Claude ran on the way (the answer's "ran").

  So the caller's tools reach it another way. A request may carry `tools` if the caller
  also gives send() a function that runs one (run_tool): for the length of the call,
  orchestra serves those tools to the command (tool_server.py), and each time Claude calls
  one, that function runs it. What a tool may do is still decided where it always is, by
  the caller. A call that's given tools doesn't get the web ones too, unless the request
  says "web": true.

  The command takes one prompt, not a list of messages. A request with one user message
  is passed on as it is. A longer conversation is written out into the prompt, each earlier
  turn marked with who said it, and each tool used earlier with what it returned, followed
  by the newest message (_folded). So Claude reads its own earlier answers, and what it
  read then, as text it is shown, not as turns it remembers.

send() returns the same plain dict as omlx.send(), so calls.chat() records it the same way.
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from orchestra.providers import tool_server
from orchestra.providers.tool_server import ToolServer

PREFIX = "claude:"  # "claude:sonnet": the part after it is the command's --model
COMMAND = "claude"  # found on PATH. Tests point this at a script
TOOLS = ("WebSearch", "WebFetch")  # the only tools of its own Claude can start with: both only read the web
# The models a gateway lists (models()). Not a limit: whatever follows "claude:" is passed to the
# command, which knows these short names and full model names too.
LISTED = ("haiku", "sonnet", "opus", "fable")
TIMEOUT = 600  # seconds one call may take, the same as oMLX's

# Environment variables that are passed on to the command although they start with CLAUDE
# (see environment). This one is how an always-on program signs in: `claude setup-token`.
KEPT_VARIABLES = {"CLAUDE_CODE_OAUTH_TOKEN"}


class ClaudeError(Exception):
    """A call to the `claude` command failed: it isn't installed or signed in, it ran too
    long, it reported an error, or it started with tools it shouldn't have."""


class NotSupported(ClaudeError):  # noqa: N818 (the guide for apps names it; an app may catch it)
    """The request asks for something Claude can't do through the command."""


def handles(model: str) -> bool:
    """Whether a request for `model` belongs to this provider."""
    return model.startswith(PREFIX)


def check() -> None:
    """Fail now if the command isn't installed. (Whether it's signed in isn't checked: that
    would take running it, and a call that isn't signed in says so itself.)"""
    if shutil.which(COMMAND) is None:
        raise ClaudeError(f"the `{COMMAND}` command isn't installed, or isn't on PATH")


def send(request: dict, run_tool: Callable[[dict], str] | None = None) -> dict:
    """Send one chat request to Claude; return the answer as the same plain dict as omlx.send().

    `request` is {"model": "claude:<model>", "messages": [...]}: system messages, then user
    and assistant messages in turn (tool calls and their results among them, from earlier
    turns), ending with a user message. It may also hold:

        "tools"   function schemas, as for a local model. Only with `run_tool`, which runs one
                  call ({"id", "type", "function": {"name", "arguments"}}) and returns its
                  result as text: Claude calls them during this one call (tool_server.py)
        "web"     whether Claude may also search the web and open pages by itself. Left out,
                  it may when it has no other tools, and may not when it was given some

    Raises NotSupported for anything else (temperature, max_tokens, images), and for tools
    without run_tool.
    """
    system, prompt = _system_and_prompt(request)
    if not isinstance(request.get("web", True), bool):
        raise NotSupported("a Claude call's `web` is true or false")
    tools = request.get("tools") or []
    if tools and run_tool is None:
        raise NotSupported("a Claude call can take `tools` only from a caller that runs them during the call "
                           "(chat(..., run_tool=...)); over HTTP there is no way to")
    own = TOOLS if request.get("web", not tools) else ()
    model = request["model"].removeprefix(PREFIX)
    if not tools:
        return _answer(_events(run(command(model, system, own), prompt)), own, offered=[])
    with ToolServer(tools, run_tool) as server:
        printed = run(command(model, system, own, server.names), prompt, server.config())
    return _answer(_events(printed), own, offered=server.names)


def command(model: str, system: str, own: tuple[str, ...] = TOOLS, offered: list[str] | tuple = ()) -> list[str]:
    """The command line for one call. Every switch after --model is part of the lock-down.

    `own`: which of Claude Code's own tools exist for this call (the web ones, or none).
    `offered`: the names of the caller's tools, served by a tool server (send()).
    """
    allowed = [*own, *offered]
    return [
        COMMAND,
        "--print",  # answer once and exit, instead of opening the interactive program
        "--output-format", "stream-json", "--verbose",  # one JSON object per line: what it started with, each step, the result
        "--model", model,
        "--tools", ",".join(own),  # the only tools of its own that exist for this call: no bash, no file tools ("": none at all)
        *(["--allowedTools", ",".join(allowed)] if allowed else []),  # these run without asking...
        "--permission-prompts", "none",  # ...and anything that would ask is refused
        # None of this Mac's Claude Code setup: no CLAUDE.md, skills, plugins or hooks. --safe-mode is
        # the thorough switch, but it turns tool servers off as well, so a call that offers tools
        # uses the narrower one: no settings files are read (hooks and plugins are switched on there).
        *(["--setting-sources", ""] if offered else ["--safe-mode"]),
        "--disable-slash-commands",
        "--strict-mcp-config",  # no connectors (Gmail and the like): only the tool server run() passes, if any
        "--no-session-persistence",  # Claude Code keeps no transcript: orchestra's record is the only copy
        "--system-prompt", system,  # the request's own, in place of Claude Code's (which is about coding)
    ]


def run(command: list[str], prompt: str, tool_servers: dict | None = None) -> str:
    """Run the command with `prompt` on its standard input; return what it printed.

    It runs in a new empty folder, removed afterwards, so there is no project around it.
    `tool_servers` (ToolServer.config()) is written to a file in that folder that only this
    user can read, and the command is pointed at the file: it holds the server's secret, and
    a command line can be read by every program on this Mac.
    Tests replace this function with a scripted one.
    """
    with tempfile.TemporaryDirectory(prefix="orchestra-claude-") as folder:
        if tool_servers is not None:
            file = Path(folder) / "tool-servers.json"
            file.touch(mode=0o600)
            file.write_text(json.dumps(tool_servers))
            command = [*command, "--mcp-config", str(file)]
        try:
            finished = subprocess.run(command, input=prompt, capture_output=True, text=True,
                                      cwd=folder, env=environment(), timeout=TIMEOUT)
        except FileNotFoundError:
            raise ClaudeError(f"the `{command[0]}` command isn't installed, or isn't on PATH") from None
        except subprocess.TimeoutExpired:
            raise ClaudeError(f"the `{command[0]}` command took longer than {TIMEOUT} seconds and was stopped") from None
    if not finished.stdout.strip():  # a failure it reports itself is printed as a result, and read in _answer
        raise ClaudeError(f"the `{command[0]}` command printed nothing (exit code {finished.returncode}): {finished.stderr.strip()[-500:]}")
    return finished.stdout


def environment() -> dict:
    """The environment the command runs in: this program's, without the variables that steer
    Claude Code itself (those starting with CLAUDE or ANTHROPIC).

    Two reasons. A program started from inside Claude Code inherits variables that point at
    that session's sign-in, which a new command can't use. And an ANTHROPIC_API_KEY would
    make the command bill that key instead of using the plan's sign-in, without saying so.
    """
    return {name: value for name, value in os.environ.items()
            if name in KEPT_VARIABLES or not name.startswith(("CLAUDE", "ANTHROPIC"))}


def _system_and_prompt(request: dict) -> tuple[str, str]:
    """Split a request into the system prompt and the one prompt the command takes."""
    for option in ("temperature", "max_tokens"):
        if option in request:
            raise NotSupported(f"a Claude call can't take `{option}`: the `claude` command has no such setting")
    system = [_text(message) for message in request["messages"] if message.get("role") == "system"]
    rest = [message for message in request["messages"] if message.get("role") != "system"]
    if not rest or rest[-1].get("role") != "user":
        raise NotSupported("a Claude call's last message must be from the user")
    for message in rest:
        if message.get("role") not in ("user", "assistant", "tool"):
            raise NotSupported(f"a Claude call's conversation holds user, assistant and tool messages only, not {message.get('role')!r}")
    earlier, newest = rest[:-1], _text(rest[-1])
    return "\n\n".join(system), _folded(earlier, newest) if earlier else newest


def _folded(earlier: list[dict], newest: str) -> str:
    """A conversation as one prompt: every earlier turn written out in order, each inside a
    tag saying who spoke, then the newest message. A tool used in an earlier turn is written
    as one tag holding what it returned.

        Below is our conversation so far, oldest first. ...

        <turn from="user">
        What does the plan say?
        </turn>

        <used_tool name="read_file" input='{"path": "content/plan.md"}'>
        Step 1: paint it blue.
        </used_tool>

        <turn from="assistant">
        Paint it blue.
        </turn>

        That was the conversation so far. Now reply to my newest message:

        And then?
    """
    asked = {}  # each tool call an assistant message made, by id: its result comes in a later tool message
    blocks = []
    for message in earlier:
        for call in message.get("tool_calls") or []:
            asked[call.get("id")] = call["function"]
        if message.get("role") == "tool":
            call = asked.get(message.get("tool_call_id"), {})
            blocks.append(f"<used_tool name=\"{call.get('name', 'unknown')}\" input='{call.get('arguments', '')}'>\n{_text(message)}\n</used_tool>")
        elif message.get("content") is not None or not message.get("tool_calls"):  # an assistant message that only asks for tools says nothing
            blocks.append(f'<turn from="{message["role"]}">\n{_text(message)}\n</turn>')
    tools = ' A <used_tool> tag is a tool you used then, with what it returned: a record, not a way to call one now.' if asked else ""
    turns = "\n\n".join(blocks)
    return ("Below is our conversation so far, oldest first. Each turn is inside a <turn> tag that says who spoke: "
            f'"user" is me, "assistant" is you.{tools}\n\n'
            f"{turns}\n\n"
            "That was the conversation so far. Now reply to my newest message:\n\n"
            f"{newest}")


def _text(message: dict) -> str:
    """A message's content as text. Content is a string, or a list of parts ({"type": "text", ...})."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(part, dict) and part.get("type") == "text" for part in content):
        return "\n".join(part["text"] for part in content)
    raise NotSupported("a Claude call takes text only, for now: no images or other parts")


def _events(printed: str) -> list[dict]:
    """What the command printed, as a list of events (one JSON object per line)."""
    try:
        return [json.loads(line) for line in printed.splitlines() if line.strip()]
    except json.JSONDecodeError:
        raise ClaudeError(f"the `claude` command printed something that isn't JSON: {printed.strip()[:300]}") from None


def _answer(events: list[dict], own: tuple[str, ...], offered: list[str]) -> dict:
    """Turn the command's events into the plain dict send() returns, after checking that the
    command started with the tools it was meant to have (`own` and `offered`) and no others.

    The events that matter here:
      {"type": "system", "subtype": "init", "tools": [...], "mcp_servers": [...], "model": ...}
          what the command started with: checked against the lock-down
      {"type": "assistant", ...} and {"type": "user", ...}
          Claude asking for one of its tools, and that tool's result: read by _ran
      {"type": "result", "result": "the answer", "is_error": false, "stop_reason": "end_turn",
       "modelUsage": {"<model>": {"inputTokens": ..., "outputTokens": ..., ...}}, "total_cost_usd": ...}
          the final answer, and what the whole call used
    """
    started = next((event for event in events if event.get("type") == "system" and event.get("subtype") == "init"), None)
    result = next((event for event in events if event.get("type") == "result"), None)
    if started is None or result is None:
        raise ClaudeError("the `claude` command stopped without a result")
    extra = sorted(set(started.get("tools", [])) - {*own, *offered})
    servers = [server.get("name") for server in started.get("mcp_servers", [])]
    if extra or servers != ([tool_server.NAME] if offered else []):
        raise ClaudeError(f"the `claude` command started with more than it should have (tools: {extra}, "
                          f"tool servers: {servers}): its answer is thrown away")
    missing = sorted(set(offered) - set(started.get("tools", [])))
    if missing:  # the tool server didn't connect: Claude answered without the tools it was meant to have
        raise ClaudeError(f"the `claude` command started without the caller's tools ({missing}): its answer is thrown away")
    if result.get("is_error"):
        raise ClaudeError(str(result.get("result") or result.get("subtype")))

    # Per model, over the whole call: a search's own model calls are counted here too.
    used = list(result.get("modelUsage", {}).values())
    cached = sum(model.get("cacheReadInputTokens", 0) for model in used)
    usage = {
        # Everything the models read: new tokens, plus ones written to and read from Anthropic's cache
        "prompt": sum(model.get("inputTokens", 0) + model.get("cacheCreationInputTokens", 0) for model in used) + cached,
        "completion": sum(model.get("outputTokens", 0) for model in used),
        "cached": cached,
    }
    finish_reason = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}.get(result.get("stop_reason"), result.get("stop_reason"))
    return {
        "content": result.get("result"),
        "reasoning": None,  # Claude's thinking isn't printed by the command
        "tool_calls": [],  # none for orchestra to run: Claude ran its own...
        "ran": _ran(events),  # ...and this is what they were
        "finish_reason": finish_reason,
        "model": started.get("model"),  # the full name, e.g. "claude-sonnet-5-5"
        "usage": usage,
        # Claude Code's own account of the call: per-model usage, what it would cost at list price, timings
        "server_usage": {key: result[key] for key in ("modelUsage", "total_cost_usd", "num_turns", "duration_ms", "duration_api_ms") if key in result},
        # The answer in the shape an OpenAI client expects, for the gateway to pass on
        "raw": {
            "id": f"chatcmpl-{result.get('uuid')}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": started.get("model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result.get("result")}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": usage["prompt"], "completion_tokens": usage["completion"],
                      "total_tokens": usage["prompt"] + usage["completion"],
                      "prompt_tokens_details": {"cached_tokens": cached}},
        },
    }


def _ran(events: list[dict]) -> list[dict]:
    """The tools that ran during the call, in the order Claude asked for them:

        [{"id": "toolu_1", "tool": "WebSearch", "ran_by": "claude", "input": {"query": "..."}, "result": "...", "failed": False},
         {"id": "toolu_2", "tool": "read_file", "ran_by": "orchestra", "input": {"path": "..."}, "result": "...", "failed": False}]

    `ran_by` says whose tool it was: "claude" for its own (the web ones), "orchestra" for one
    of the caller's, reached through the tool server; `id` is then the id the caller's
    run_tool was given. Claude asking for a tool, and the tool's result, are two events tied
    by that id:
      {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "toolu_1", "name": "WebSearch", "input": {...}}]}}
      {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "...", "is_error": false}]}}
    `result` is None if the call ended before the tool's result arrived.
    """
    ran = {}  # by id, in the order Claude asked
    for event in events:
        if event.get("type") not in ("assistant", "user"):
            continue
        content = event.get("message", {}).get("content")
        for part in content if isinstance(content, list) else []:
            if part.get("type") == "tool_use":
                name = str(part.get("name"))  # one of the caller's is called "mcp__orchestra__<its name>"
                ran[part["id"]] = {"id": part["id"], "tool": name.removeprefix(tool_server.PREFIX),
                                   "ran_by": "orchestra" if name.startswith(tool_server.PREFIX) else "claude",
                                   "input": part.get("input"), "result": None, "failed": False}
            elif part.get("type") == "tool_result" and part.get("tool_use_id") in ran:
                ran[part["tool_use_id"]].update(result=_result_text(part.get("content")), failed=bool(part.get("is_error")))
    return list(ran.values())


def _result_text(content) -> str:
    """A tool result as text. It's a string, or a list of parts; parts that are all text are
    joined, and anything else is kept as JSON."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content and all(isinstance(part, dict) and part.get("type") == "text" for part in content):
        return "\n".join(part.get("text", "") for part in content)
    return json.dumps(content)


# The `claude` command doesn't say its models' context windows, so this is the one every Claude
# model it offers has at least: a floor, used only to decide when a session is compacted.
CONTEXT_WINDOW = 200_000


def models() -> list[dict]:
    """Claude's models as entries for a gateway's model list, in the OpenAI shape:
    [{"id": "claude:sonnet", "object": "model", "owned_by": "anthropic"}, ...].
    None if the command isn't installed: then no Claude call could work."""
    if shutil.which(COMMAND) is None:
        return []
    return [{"id": PREFIX + name, "object": "model", "owned_by": "anthropic"} for name in LISTED]


def error_response(error: ClaudeError) -> tuple[int, dict]:
    """A failed send() as (HTTP status, error object), for a gateway to pass on. A request Claude
    can't take is the caller's to fix (400); anything else is the command failing behind the
    gateway (502, the usual status for that)."""
    if isinstance(error, NotSupported):
        return 400, {"message": str(error), "type": "invalid_request_error"}
    return 502, {"message": str(error), "type": "claude_error"}
