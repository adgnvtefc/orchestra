"""Control plane: load config, build what the agent needs, hand it over, run.

The orchestrator wires things together and does no work itself. It never reads from or
prints to the terminal: interfaces (interfaces/cli.py now, maybe a web UI later) drive it through
new_conversation() / resume_conversation() and Conversation.turn(), and supply the
approver, which is how *they* ask a human. Nothing here imports an interface.
"""

import shutil
import tempfile
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from orchestra import providers, records
from orchestra.agent import run_agent
from orchestra.config import Project, RunConfig, resolve_agent, resolve_run_config
from orchestra.environment import provision
from orchestra.policy import Approver, Policy, deny_all, require_sandbox_for_auto_approval
from orchestra.provenance import agent_version
from orchestra.sandbox import Seatbelt, Unsandboxed, default_sandbox
from orchestra.session import Session
from orchestra.symphony import EPHEMERAL_NOTE, FOLDERS, Symphony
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

    def note(self, text: str) -> None:
        """Add a message to the session without running a turn: something that happened outside
        it, which its later turns should know ("Sent Tue 8:00 AM: gym"). No model is called.
        It's kept as the agent's own message, and the trace gets a "note" line so the session's
        history shows it in order. In a symphony it waits its turn like a turn does, so it can
        never land in the middle of one."""
        if not text.strip():
            raise ValueError("a note needs some text")
        if self.session.symphony:
            with Symphony.open(self.session.symphony, app=self.session.app).turn_lock():
                self._note(text)
        else:
            self._note(text)

    def _note(self, text: str) -> None:
        self.session.append({"role": "assistant", "content": text})
        if not self.session.ephemeral:
            with Tracer(self.session.trace_path) as tracer:
                tracer.note(text)

    def repair(self) -> None:
        """After a turn was interrupted: make the history valid to send again."""
        self.session.repair()

    def end(self) -> None:
        """The app is done with this session. In a symphony, its scratch folder is deleted (R28):
        drafts don't outlast the session. Everything else stays, and it can still be resumed,
        with an empty scratch. Outside a symphony there's nothing to clear yet.

        An ephemeral session is removed entirely: nothing of it is left (R5)."""
        if self.session.ephemeral:
            self.session.discard()
        else:
            self.session.clear_scratch()


def new_conversation(  # noqa: PLR0913 (the public call: each input is a named option)
    agent_name: str = "base",
    *,
    app: str,
    project: Project | None = None,
    approver: Approver = deny_all,
    sandbox: Seatbelt | Unsandboxed | None = None,
    workspace: Path | None = None,
    environment: str | None = None,
    symphony: Symphony | None = None,
    ephemeral: bool = False,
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
    `ephemeral`: record nothing and keep nothing (R5): the session lives in a temporary folder
    outside ~/.orchestra, removed by conv.end() (or, failing that, when the conversation is
    dropped or the program exits). It can't be resumed. In a symphony it can read everything
    and change nothing (R25).
    """
    # Check everything first: a bad combination or a typo should fail before any folder is created.
    sandbox = sandbox or default_sandbox()
    require_sandbox_for_auto_approval(approver, sandbox)
    project = project or Project.find(Path.cwd())
    rc = resolve_run_config(agent_name, project, workspace=workspace, environment=environment)
    records.check_app(app)
    if symphony is not None:
        check_symphony(symphony, app, agent_name)
    providers.check(rc.agent["model"])  # a missing API key (or claude command) fails here, before a session is created
    session = start_session(rc, project, app, symphony, ephemeral)
    toolset = build_toolset(session, rc.agent.get("tools", []), approver, sandbox, project)
    conversation = Conversation(session, rc.agent, toolset)
    if ephemeral:  # if the app never calls end(): removed when the conversation is dropped, or at exit
        weakref.finalize(conversation, session.discard)
    return conversation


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
    providers.check(agent["model"])  # a missing API key (or claude command) fails here, before any turn runs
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


def start_session(rc: RunConfig, project: Project, app: str, symphony: Symphony | None = None,
                  ephemeral: bool = False) -> Session:
    """Create a session for `rc` and set its workspace up. The system prompt is pinned here.
    A symphony's session is kept in the symphony's folder; an ephemeral one in a temporary
    folder outside orchestra, so nothing of it is kept or listed.

    If setup fails, the session is removed: one that never got set up has nothing worth keeping.
    """
    # A symphony's session starts knowing what's in the symphony (R21): its overview follows the
    # agent's own prompt, and like the prompt it's pinned now, so later changes reach the next session.
    system_prompt = f"{rc.system_prompt}\n\n{symphony.overview()}" if symphony else rc.system_prompt
    if symphony and ephemeral:
        system_prompt += f"\n\n{EPHEMERAL_NOTE}"
    if ephemeral:
        root = Path(tempfile.mkdtemp(prefix="orchestra-ephemeral-"))
    else:
        root = symphony.sessions_dir if symphony else sessions_dir(app)
    session = Session.create(
        root, rc.agent["name"], system_prompt, agent_version(rc.agent), rc.workspace, rc.environment,
        config_root=project.root, app=app, symphony=symphony.name if symphony else None, ephemeral=ephemeral,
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
        # an ephemeral session changes nothing in the symphony (R25): only its own scratch is writable
        folders = tuple(Folder(name, paths[name], writable and (name == "scratch" or not session.ephemeral))
                        for name, writable, _ in FOLDERS)
        kinds = project.link_kinds()
        for link in symphony.links:
            kind = kinds.get(link["kind"])
            if kind is None:  # an app's own kind it hasn't given us: the link is listed, just unreadable
                links += (OpenableLink(link["name"], partial(_no_reader, link["kind"])),)
                continue
            links += (OpenableLink(link["name"], partial(kind.read, link["target"])),)
            if kind.folder:
                folders += (Folder(link["name"], Path(link["target"]), link["writable"] and not session.ephemeral),)
    # the interface chose whether to sandbox; the session's environment says what its commands need
    context = ToolContext(
        workspace=session.workspace, env=session.environment_variables, sandbox=sandbox.with_rules(session.sandbox_rules),
        folders=folders, links=links, folders_dir=session.folders_dir if folders else None,
        session=session.id, symphony=session.symphony,
    )
    return Toolset(tools, Policy(approver), context, project.tools())


def _no_reader(kind: str) -> str:
    return f"No reader for links of kind {kind!r} here: the app that uses this symphony provides it."
