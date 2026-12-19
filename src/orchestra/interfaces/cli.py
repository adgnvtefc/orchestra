"""Terminal interface: parse the command line, chat turn by turn, ask the human y/N.

Everything that reads from or prints to the terminal lives here. The orchestrator does
neither: this module drives it through new_conversation() / resume_conversation() and
Conversation.turn(), and hands it terminal_approver as the way to ask a human.

    orchestra "task"                  one task, as a new one-turn session (same as `orchestra run "task"`)
    orchestra chat                    a conversation, turn by turn
    orchestra chat --resume <id>      continue a saved conversation
    orchestra gateway [--port N]      serve the chat layer over HTTP for other apps (gateway.py)
    orchestra log [APP] [--show ID]   read the records back: totals per app, an app's latest, one record
    orchestra ui [--port N]           show what orchestra holds as a web page, on this Mac (ui.py)
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from orchestra import records
from orchestra.config import Project, ProjectToolsError
from orchestra.interfaces import gateway, ui
from orchestra.interfaces.wording import count, duration, tokens
from orchestra.orchestrator import Conversation, new_conversation, resume_conversation, session_exists
from orchestra.policy import NobodyToAskError, approve_all, asks_human, deny_all, require_sandbox_for_auto_approval
from orchestra.providers import MissingAPIKey
from orchestra.sandbox import Unsandboxed, default_sandbox

# Who the CLI's sessions work for: its sessions and model calls are kept under this app,
# in ~/.orchestra/orchestra-cli/.
APP = "orchestra-cli"
SHOWN_ARGUMENT, SHOWN_RESULT = 300, 200  # how many characters of a tool's argument, and of its result, the terminal shows


# this approver is currently only called from within the policy class
@asks_human
def terminal_approver(name: str, arguments: dict) -> str | None:
    """Ask the human at the terminal. Only an explicit "y" approves.

    Everything goes to stderr, prompt included (input()'s own prompt would go to stdout):
    stdout is only the answer, so `answer=$(orchestra ...)` still shows you the question.
    """
    print(f"\n  agent wants to run {name}", file=sys.stderr)
    for key, value in arguments.items():
        text = str(value)
        print(f"    {key}: {text if len(text) <= SHOWN_ARGUMENT else text[:SHOWN_ARGUMENT] + '...'}", file=sys.stderr)
    print("  allow? [y/N] ", end="", file=sys.stderr, flush=True)
    try:
        answer = input().strip().lower()
    except EOFError:  # no terminal attached (e.g. piped input): nobody to ask, so Policy refuses as deny_all would
        raise NobodyToAskError from None
    if answer == "y":
        return None
    return f"The user declined this {name} call. Try a different approach or ask the user."


def show_step(event: dict) -> None:
    """Print each tool call as it finishes: what the agent ran, and the start of what it got back.
    To stderr: progress, not the answer.

    Listens to the turn's trace events (Conversation.turn's on_event): a tool_run event
    carries the name, arguments, and result live, though the trace file only references
    the tool's record. Everything else (model calls, turn_start/turn_end) isn't shown step by step.
    """
    if event["event"] != "tool_run":
        return
    print(f"[step {event['step']}] {event['name']}({event['arguments']})", file=sys.stderr)
    result = event["result"]
    print(f"  -> {result if len(result) <= SHOWN_RESULT else result[:SHOWN_RESULT] + '...'}", file=sys.stderr)


def turn_summary(summary: dict) -> str:
    """One line about what a turn cost: (3 model calls · 2 tool calls · 1,904 prompt tokens, 0 cached · 4.2s)"""
    parts = [count(summary["steps"], "model call"), count(summary["tool_calls"], "tool call")]
    used = summary["tokens"]
    if used["prompt"]:  # a server that reports no usage gets no token figures
        parts.append(f"{used['prompt']:,} prompt tokens, {used['cached']:,} cached")
    parts.append(f"{summary['seconds']:.1f}s")
    return f"({' · '.join(parts)})"


def chat(conv: Conversation) -> None:
    """Talk to the agent turn by turn, until /exit, Ctrl-D, or Ctrl-C at the prompt.

    Ctrl-C *during* a turn stops just that turn: the history is repaired (an unanswered
    tool call would make the next request fail) and you get the prompt back. So does an
    error, like the model server going away.
    """
    session = conv.session
    turns = session.next_turn - 1
    print(f"session {session.id}  ({'resumed, ' + str(turns) + ' turns so far' if turns else 'new'})")
    print(f"workspace {session.workspace}")
    print("Type /exit or press Ctrl-D to leave.\n")
    while True:
        try:
            task = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl-D / Ctrl-C at the prompt: leave
            print()
            break
        if not task:
            continue
        if task in ("/exit", "/quit"):
            break
        try:
            result = conv.turn(task, on_event=show_step)
        except KeyboardInterrupt:
            conv.repair()
            print("\n(turn interrupted)\n")
            continue
        except Exception as e:  # keep the conversation alive; the trace has the details
            conv.repair()
            print(f"\n(turn failed: {type(e).__name__}: {e})\n", file=sys.stderr)
            continue
        if result.summary:
            print(turn_summary(result.summary), file=sys.stderr)
        print(f"\n{result.answer}\n")
    print(f"Session saved. Continue it with: orchestra chat --resume {session.id}")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (see the module docstring). `argv` defaults to the real command line;
    tests pass their own list."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in ("run", "chat", "gateway", "log", "ui", "-h", "--help"):
        argv = ["run", *argv]  # plain `orchestra "task"` keeps working

    # Options for setting up a new session, shared by both commands.
    new_session = argparse.ArgumentParser(add_help=False)
    new_session.add_argument("--agent", help="which agent in agents/ to run (default: base)")
    new_session.add_argument(
        "--config-root",
        metavar="PATH",
        help="the folder with agents/ and environments/ (default: the nearest one at or above the current folder)",
    )
    # How "ask" tools get answered: a y/N prompt by default, or one of these (not both).
    approval = new_session.add_mutually_exclusive_group()
    approval.add_argument(
        "--unattended",
        action="store_true",  # a flag: present means True, absent means False
        help="never prompt; tools that would ask for approval are declined",
    )
    approval.add_argument(
        "--yes",
        action="store_true",
        help="never prompt; approve every tool call (only with the sandbox: it's what keeps you safe then)",
    )
    new_session.add_argument(
        "--no-sandbox",
        action="store_true",
        help="run bash commands unconfined, with your full permissions (default: sandboxed to the workspace on macOS)",
    )
    new_session.add_argument(
        "--workspace",
        help="an existing folder for the agent to work in (default: a fresh folder inside the session)",
    )
    new_session.add_argument(
        "--environment",
        help="environment from environments/ to set the workspace up with, or 'none' (default: the agent file's)",
    )

    # this block is ai generated and i am trusting it works
    parser = argparse.ArgumentParser(prog="orchestra", description="Run an agent.")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", parents=[new_session], help="run one task as a new session")
    # nargs="+" collects every remaining word, so quotes around the task are optional
    run_cmd.add_argument("task", nargs="+", help="what the agent should do")
    chat_cmd = commands.add_parser("chat", parents=[new_session], help="talk to an agent, turn by turn")
    chat_cmd.add_argument("--resume", metavar="SESSION_ID", help="continue a saved session")
    gateway_cmd = commands.add_parser("gateway", help="serve the chat layer over HTTP, for other apps")
    gateway_cmd.add_argument("--port", type=int, help=f"port on 127.0.0.1 (default: $PORT, else {gateway.DEFAULT_PORT})")
    log_cmd = commands.add_parser("log", help="read the records back: totals per app, an app's latest records, or one")
    log_cmd.add_argument("app", nargs="?", help="an app: its totals and latest records (default: totals for every app)")
    log_cmd.add_argument("--limit", type=int, default=20, help="how many of the app's latest records to list (default 20)")
    log_cmd.add_argument("--show", metavar="RECORD_ID", help="print one whole record, from any app")
    ui_cmd = commands.add_parser("ui", help="show what orchestra holds as a web page, on this Mac")
    ui_cmd.add_argument("--port", type=int, help=f"port on 127.0.0.1 (default: $PORT, else {ui.DEFAULT_PORT})")
    args = parser.parse_args(argv)
    if args.command == "log":  # reads files only: no .env, no model
        show_log(args, log_cmd)
        return
    if args.command == "ui":  # reads files only too
        port = _port(args, ui_cmd, ui.DEFAULT_PORT)
        serve(ui.make_server, port, ui_cmd, f"orchestra ui on http://127.0.0.1:{port}")
        return
    # The terminal's way of supplying the API key: a .env file (here or above). The harness
    # itself only reads environment variables, so programs using it as a library choose their own.
    load_dotenv()

    if args.command == "gateway":
        port = _port(args, gateway_cmd, gateway.DEFAULT_PORT)
        serve(gateway.make_server, port, gateway_cmd,
              f"orchestra gateway on http://127.0.0.1:{port}  (an app's base URL: http://127.0.0.1:{port}/<app>/v1)")
        return

    # The terminal decides how to ask a human; the orchestrator just uses whatever it's given.
    approver = deny_all if args.unattended else approve_all if args.yes else terminal_approver
    sandbox = Unsandboxed() if args.no_sandbox else default_sandbox()
    try:
        require_sandbox_for_auto_approval(approver, sandbox)  # fail here, before anything is created
    except ValueError as e:
        (run_cmd if args.command == "run" else chat_cmd).error(str(e))
    workspace = Path(args.workspace).expanduser() if args.workspace else None
    command = run_cmd if args.command == "run" else chat_cmd

    if not getattr(args, "resume", None):  # a new session: find its config, check the agent name
        new = dict(project=_project(args, command), approver=approver, sandbox=sandbox, workspace=workspace,
                   environment=args.environment)

    if args.command == "run":
        task = " ".join(args.task).strip()
        if not task:
            run_cmd.error("the task is empty")  # prints usage and exits, like any other bad argument

    if getattr(args, "resume", None):
        _check_resume(args, workspace, chat_cmd)

    # The one place a conversation is opened; problems become usage errors, not tracebacks.
    try:
        if getattr(args, "resume", None):
            conv = resume_conversation(args.resume, approver=approver, sandbox=sandbox)  # per run, not fixed
        else:
            conv = new_conversation(args.agent or "base", app=APP, **new)
    except (MissingAPIKey, ProjectToolsError) as e:  # ProjectToolsError: a resumed session's project tools.py
        command.error(str(e))

    if args.command == "run":
        try:
            result = conv.turn(task, on_event=show_step)
        finally:
            # stderr, so stdout stays just the answer (useful when scripts capture it); printed
            # even after a crash, so you can find the trace
            print(f"session: {conv.session.id}  trace: {conv.session.trace_path.name}", file=sys.stderr)
        if result.summary:
            print(turn_summary(result.summary), file=sys.stderr)
        print(result.answer)
        return
    chat(conv)


def _project(args: argparse.Namespace, command: argparse.ArgumentParser) -> Project:
    """The project a new session's agent comes from: --config-root, else the nearest one at or
    above the current folder. No project, a broken tools.py, or an agent name that isn't in it
    is a usage error (prints usage and exits)."""
    try:
        project = Project.at(Path(args.config_root).expanduser()) if args.config_root else Project.find(Path.cwd())
    except FileNotFoundError as e:
        command.error(f"{e}. Run from a project with agents/, or pass --config-root")
    except ProjectToolsError as e:
        command.error(str(e))
    agents = project.agents()
    if (args.agent or "base") not in agents:  # a typo fails here, with the list of real ones
        command.error(f"argument --agent: invalid choice: {args.agent or 'base'!r} (choose from {', '.join(agents)})")
    return project


def _check_resume(args: argparse.Namespace, workspace: Path | None, chat_cmd: argparse.ArgumentParser) -> None:
    """A session's agent, workspace, and environment are fixed when it's created: resuming with
    any of them, or with an id that is no session, is a usage error."""
    fixed = [flag for flag, value in (("--agent", args.agent), ("--workspace", workspace),
                                      ("--environment", args.environment), ("--config-root", args.config_root)) if value]
    if fixed:
        chat_cmd.error(f"{', '.join(fixed)} can't be changed when resuming: the session keeps what it started with")
    if not session_exists(args.resume):
        chat_cmd.error(f"no session {args.resume!r}")


def _port(args: argparse.Namespace, command: argparse.ArgumentParser, default: int) -> int:
    """The port a serving command listens on: --port, else $PORT (how launchd sets it), else `default`.
    $PORT is read only by those commands, so a stray non-number in it can't break the others."""
    port = args.port or os.environ.get("PORT", default)
    try:
        return int(port)
    except ValueError:
        command.error(f"PORT must be a number, not {port!r}")


def serve(make_server, port: int, command: argparse.ArgumentParser, announcement: str) -> None:
    """Run a server (the gateway's or the UI's) until Ctrl-C, or launchd stops it. Its
    request log goes to stderr."""
    try:
        server = make_server(port)
    except (MissingAPIKey, ValueError) as e:  # ValueError: the model server's URL is the gateway itself
        command.error(str(e))
    except OSError as e:  # the port is taken: often another copy of the same server
        command.error(f"can't listen on 127.0.0.1:{port}: {e.strerror}")
    print(announcement, file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(file=sys.stderr)
    finally:
        server.server_close()


def show_log(args: argparse.Namespace, command: argparse.ArgumentParser) -> None:
    """`orchestra log`: one line per app; `orchestra log APP`: its totals, then its latest
    records; `orchestra log --show ID`: one record, whole. Everything to stdout."""
    try:
        _print_log(args, command)
    except ValueError as e:  # a damaged log line: records.read says which file and line
        command.error(str(e))


def _print_log(args: argparse.Namespace, command: argparse.ArgumentParser) -> None:
    if args.show:
        record = records.find(args.show)
        if record is None:
            command.error(f"no record {args.show!r}")
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return
    known = records.apps()
    if args.app is None:
        if not known:
            print(f"no records yet in {records.ORCHESTRA_DIR}")
        for app in known:
            print(f"{app:<24} {_totals_line(records.summarize(records.read(app)))}")
        return
    if args.app not in known:
        command.error(f"no records for {args.app!r} (apps with records: {', '.join(known) or 'none'})")
    every = list(records.read(args.app))
    print(f"{args.app}: {_totals_line(records.summarize(every))}\n")
    for record in every[-args.limit:] if args.limit > 0 else []:
        print(_record_line(record))


def _totals_line(totals: dict) -> str:
    """4,163 calls · 1 error · 6 cut off · 2.3M tokens in (1.1M cached), 96K out · 11h 32m · 2026-11-13 to 2026-11-14"""
    used = totals["tokens"]
    parts = [count(totals["chats"], "call")]
    if totals["tools"]:
        parts.append(count(totals["tools"], "tool run"))
    if totals["errors"]:
        parts.append(count(totals["errors"], "error"))
    if totals["cut_off"]:
        parts.append(f"{totals['cut_off']:,} cut off")
    parts.append(f"{tokens(used['prompt'])} tokens in ({tokens(used['cached'])} cached), {tokens(used['completion'])} out")
    parts.append(duration(totals["seconds"]))
    if totals["first"]:
        first, last = totals["first"][:10], totals["last"][:10]
        parts.append(first if first == last else f"{first} to {last}")
    return " · ".join(parts)


def _record_line(record: dict) -> str:
    """One record in a line: when, its id, then what it was and how it went."""
    when = record["time"][:19].replace("T", " ")
    if record["kind"] == "chat":
        usage = record.get("usage") or {}
        what = f"{record['request']['model']}  {usage.get('prompt', 0):,} in, {usage.get('completion', 0):,} out"
        how = (record.get("response") or {}).get("finish_reason")
    else:
        what = f"tool  {record.get('approval') or 'not asked'}"
        how = None
    outcome = f"ERROR {record['error']}" if record["error"] else how or "ok"
    return f"{when}  {record['id']}  {what}  {duration(record['seconds'] or 0)}  {outcome}"
