"""Control plane: load config, build what the agent needs, hand it over, run.

The orchestrator wires things together and does no work itself. It never reads from or
prints to the terminal: interfaces (interfaces/cli.py now, maybe a web UI later) drive it through
new_conversation() / resume_conversation() and Conversation.turn(), and supply the
approver, which is how *they* ask a human. Nothing here imports an interface.
"""

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from orchestra import records
from orchestra.agent import run_agent
from orchestra.config import Project, RunConfig, resolve_agent, resolve_run_config
from orchestra.environment import provision
from orchestra.policy import Approver, Policy, deny_all, require_sandbox_for_auto_approval
from orchestra.provenance import agent_version
from orchestra.sandbox import Seatbelt, Unsandboxed, default_sandbox
from orchestra.providers import omlx
from orchestra.session import Session
from orchestra.symphony import FOLDERS, Symphony
from orchestra.tools import Folder, OpenableLink, ToolContext, Toolset
from orchestra.tracer import Tracer

def sessions_dir(app: str) -> Path:
    """Where `app`'s sessions (conversations, traces, default workspaces) are stored:
    ~/.orchestra/<app>/sessions/. Deliberately *outside* this project: tools that walk up
    looking for their config (git, pytest, uv) would otherwise find the harness's own .git
    and pyproject.toml from inside every workspace."""
    return records.app_dir(app) / "sessions"


def find_session(session_id: str) -> Path | None:
    """The folder that holds session `session_id`, whichever app it belongs to, or None.

    Session ids are unique, so resuming never needs the app's name. Sessions from before
    they were grouped by app are in ~/.orchestra/sessions/, which is looked in last.
    """
    if not session_id or "/" in session_id or session_id.startswith("."):  # an id, not a path
        return None
    roots = [*sorted(records.ORCHESTRA_DIR.glob("*/sessions")),
             *sorted(records.ORCHESTRA_DIR.glob("*/symphonies/*/sessions")),  # sessions inside symphonies
             records.ORCHESTRA_DIR / "sessions"]
    for root in roots:
        if (root / session_id / "session.json").is_file():
            return root
    return None


@dataclass(frozen=True)
class TurnResult:
    answer: str
    summary: dict | None  # the trace's turn_end (outcome), plus totals: steps, tool_calls, tokens, seconds


class Conversation:
    """A session plus everything its turns need. What an interface talks to."""

    def __init__(self, session: Session, agent: dict, toolset: Toolset):
        self.session = session
        self.agent = agent  # the resolved agent config each turn runs with
        self.toolset = toolset

    def turn(self, task: str, on_event: Callable[[dict], None] | None = None) -> TurnResult:
        """Run one turn. Its trace file is created first, so the turn counts even if it crashes.

        `on_event` is called with each trace event as it happens: how the interface shows
        progress: the same events the trace file gets, plus the details the trace only
        references (a tool_run event also carries the tool's name, arguments, and result).
        """
        # A symphony's sessions take turns: this waits while another of its sessions runs one (R23).
        if self.session.symphony:
            with Symphony.open(self.session.symphony, app=self.session.app).turn_lock():
                return self._turn(task, on_event)
        return self._turn(task, on_event)

    def _turn(self, task: str, on_event: Callable[[dict], None] | None) -> TurnResult:
        # appends this turn to the session's trace: sessions/<id>/trace.jsonl
        listeners = [on_event] if on_event else []
        with Tracer(self.session.trace_path, listeners, turn=self.session.next_turn) as tracer:
            answer = run_agent(task, self.session, self.agent, self.toolset, tracer)
        return TurnResult(answer, tracer.summary)

    def repair(self) -> None:
        """After a turn was interrupted: make the history valid to send again."""
        self.session.repair()

    def end(self) -> None:
        """The app is done with this session. In a symphony, its scratch folder is deleted (R28):
        drafts don't outlast the session. Everything else stays, and it can still be resumed,
        with an empty scratch. Outside a symphony there's nothing to clear yet."""
        self.session.clear_scratch()


def new_conversation(
    agent_name: str = "base",
    *,
    app: str,
    project: Project | None = None,
    approver: Approver = deny_all,
    sandbox: Seatbelt | Unsandboxed | None = None,
    workspace: Path | None = None,
    environment: str | None = None,
    symphony: Symphony | None = None,
) -> Conversation:
    """Start a new session for `agent_name`, set its workspace up, and get it ready for turns.

    `app`: who the session works for, e.g. "jewels" (orchestra's own: "orchestra-cli", "orchestra-<name>").
    Required: the session is kept in ~/.orchestra/<app>/sessions/, and every model call it
    makes is recorded under it (records.py).

    `approver`: how "ask" tools get answered. The default, deny_all, is the safe one: an
    interface that can ask a human passes its own (interfaces/cli.py passes terminal_approver).
    approve_all is refused unless sandboxed.
    `sandbox`: how bash commands are confined; None means default_sandbox() (Seatbelt on macOS).
    `workspace` / `environment`: override the agent file's; see config.
    `project`: where agents/ and environments/ are, plus the project's own tools; None means
    Project.find() from the current directory, the way git finds .git.
    `symphony`: the symphony this session belongs to (symphony.py). It's kept in the symphony's
    folder, `agent_name` must be one of the symphony's agents, and its records name the symphony.
    """
    # Check everything first: a bad combination or a typo should fail before any folder is created.
    sandbox = sandbox or default_sandbox()
    require_sandbox_for_auto_approval(approver, sandbox)
    project = project or Project.find(Path.cwd())
    rc = resolve_run_config(agent_name, project, workspace=workspace, environment=environment)
    records.check_app(app)
    if symphony is not None:
        check_symphony(symphony, app, agent_name)
    omlx.client()  # a missing API key fails here, before a session is created (oMLX: the only provider)
    session = start_session(rc, project, app, symphony)
    toolset = build_toolset(session, rc.agent.get("tools", []), approver, sandbox, project)
    return Conversation(session, rc.agent, toolset)


def resume_conversation(
    session_id: str,
    *,
    project: Project | None = None,
    approver: Approver = deny_all,
    sandbox: Seatbelt | Unsandboxed | None = None,
) -> Conversation:
    """Reopen a saved session and get it ready for more turns.

    The session keeps what it was created with (system prompt, workspace, environment);
    model, temperature, max_steps, and tools come from the agent file as it is *now*,
    and each turn's trace records exactly what that turn used.

    `project` supplies the project's own tools. The agent file is always read from the
    folder the session was created in (wherever you resume from); only sessions from before
    that was recorded fall back to `project`'s root, or Project.find() from here.
    """
    sandbox = sandbox or default_sandbox()
    require_sandbox_for_auto_approval(approver, sandbox)
    root = find_session(session_id)
    if root is None:
        raise ValueError(f"no session {session_id!r}")
    session = Session.load(root, session_id)  # also repairs an interrupted history
    caller = project or Project.find(session.config_root or Path.cwd())
    project = Project(session.config_root or caller.root, caller.extra_tools, caller.extra_link_kinds)
    agent = resolve_agent(session.agent, project)
    agent["environment"] = session.environment  # what the workspace was set up with, not today's file
    omlx.client()  # a missing API key fails here, before any turn runs
    toolset = build_toolset(session, agent.get("tools", []), approver, sandbox, project)
    return Conversation(session, agent, toolset)


def session_exists(session_id: str) -> bool:
    return find_session(session_id) is not None


def run(task: str, agent_name: str = "base", **options) -> str:
    """One task as a new one-turn session; returns the answer. `options` as for new_conversation
    (`app` is required there, so here too)."""
    return new_conversation(agent_name, **options).turn(task).answer


def check_symphony(symphony: Symphony, app: str, agent_name: str) -> None:
    """Raise ValueError unless a session of `app` running `agent_name` can belong to `symphony`."""
    if symphony.app != app:
        raise ValueError(f"symphony {symphony.name!r} belongs to the app {symphony.app!r}, not {app!r}")
    if agent_name not in symphony.agents:
        raise ValueError(f"{agent_name!r} isn't one of the agents of symphony {symphony.name!r} "
                         f"({', '.join(symphony.agents) or 'none yet'}): add it with add_agent() first")


def start_session(rc: RunConfig, project: Project, app: str, symphony: Symphony | None = None) -> Session:
    """Create a session for `rc` and set its workspace up. The system prompt is pinned here.
    A symphony's session is kept in the symphony's folder.

    If setup fails, the session is removed: one that never got set up has nothing worth keeping.
    """
    # A symphony's session starts knowing what's in the symphony (R21): its overview follows the
    # agent's own prompt, and like the prompt it's pinned now, so later changes reach the next session.
    system_prompt = f"{rc.system_prompt}\n\n{symphony.overview()}" if symphony else rc.system_prompt
    session = Session.create(
        symphony.sessions_dir if symphony else sessions_dir(app), rc.agent["name"], system_prompt,
        agent_version(rc.agent), rc.workspace, rc.environment,
        config_root=project.root, app=app, symphony=symphony.name if symphony else None,
    )
    if rc.environment:
        try:
            provision(rc.environment, session.workspace)
        except Exception:
            shutil.rmtree(session.dir)
            raise
    return session


def build_toolset(
    session: Session, tools: list[str], approver: Approver, sandbox: Seatbelt | Unsandboxed, project: Project
) -> Toolset:
    """The tools for a turn of `session`: confined to its workspace, with its environment's variables.
    A symphony's session also gets the symphony's folders (symphony.FOLDERS; its own workspace is
    its scratch folder) and its links: each opens with open_link, and a folder link is one more
    named folder too, writable only if the link says so.

    Built from the session (not the config) so a resumed session works on the same folder
    with the same variables it started with.
    """
    folders, links = (), ()
    if session.symphony:
        symphony = Symphony.open(session.symphony, app=session.app)
        paths = symphony.folder_paths(scratch=session.workspace)
        folders = tuple(Folder(name, paths[name], writable) for name, writable, _ in FOLDERS)
        kinds = project.link_kinds()
        for link in symphony.links:
            kind = kinds.get(link["kind"])
            if kind is None:  # an app's own kind it hasn't given us: the link is listed, just unreadable
                links += (OpenableLink(link["name"], partial(_no_reader, link["kind"])),)
                continue
            links += (OpenableLink(link["name"], partial(kind.read, link["target"])),)
            if kind.folder:
                folders += (Folder(link["name"], Path(link["target"]), link["writable"]),)
    # the interface chose whether to sandbox; the session's environment says what its commands need
    context = ToolContext(
        workspace=session.workspace, env=session.environment_variables, sandbox=sandbox.with_rules(session.sandbox_rules),
        folders=folders, links=links,
    )
    return Toolset(tools, Policy(approver), context, project.tools())


def _no_reader(kind: str) -> str:
    return f"No reader for links of kind {kind!r} here: the app that uses this symphony provides it."
