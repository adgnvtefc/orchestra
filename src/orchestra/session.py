"""Sessions: a conversation that persists across turns and can be resumed from disk.

A session is the agent's *memory*: every message of the conversation, never rewritten. A
trace is the *record* of what happened. What the model is actually sent is the whole memory
until it grows long; after that a shorter form, worked out by compaction.py.

On disk, one folder per session:

    sessions/<id>/session.json      id, app, symphony, ephemeral, agent, agent_version, workspace, config_root, environment, created: written once
    sessions/<id>/messages.jsonl    the conversation, one message per line, appended as it happens
    sessions/<id>/trace.jsonl       the session's history, in order: each turn's events (tracer.py)
    sessions/<id>/compaction.json   only once it was compacted: what the model is sent in place of the
                                    older messages (compaction.py owns it)
    sessions/<id>/workspace/        where the agent works, unless the session was given another folder
    sessions/<id>/folders/          a symphony session's only: where its commands run, a shortcut to each
                                    of its named folders (made by the bash tool; removed with its scratch)

A turn is one instruction plus everything the agent does about it: one run of the loop.
The trace's turn_start lines are the *only* record of which turns happened. Writing
turn_start is the first thing a turn does, so a turn that crashes or is killed still counts.

This module only reads and writes files. It knows nothing about models or tools.
"""

import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from orchestra.environment import Environment, fill_workspace
from orchestra.sandbox import SandboxRules
from orchestra.tracer import TRACE_FILE, count_turns

SESSION_FILE = "session.json"
MESSAGES_FILE = "messages.jsonl"

# What a tool call that never got its result is answered with on resume.
INTERRUPTED = "Interrupted: the session stopped before this tool call ran, so it has no result. Run it again if you still need it."


def new_session_id(agent: str) -> str:
    """2026-10-20T14-03-22_base_1a2b: sorts by time; the suffix keeps same-second sessions apart."""
    return f"{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}_{agent}_{uuid.uuid4().hex[:4]}"


def describe_id(session_id: str) -> str:
    """What a session id says, in words: "agent planner, started 2026-11-22 01:19".

    The time has no "_" and the suffix is hex, so the agent is everything between the first
    and last "_", even when its name has "_" in it. An id that isn't in this format gets "".
    """
    started, _, rest = session_id.partition("_")
    agent, _, suffix = rest.rpartition("_")
    try:
        when = datetime.strptime(started, "%Y-%m-%dT%H-%M-%S")
    except ValueError:
        return ""
    if not agent or not suffix:
        return ""
    return f"agent {agent}, started {when:%Y-%m-%d %H:%M}"


def list_sessions(root: Path) -> list[dict]:
    """The sessions kept in `root`, newest first: each one's session.json, as written. A folder
    without one isn't a session. Only reads: nothing is repaired (Session.load does that, when
    a session is continued)."""
    if not root.is_dir():
        return []
    folders = sorted((folder for folder in root.iterdir() if (folder / SESSION_FILE).is_file()), reverse=True)
    return [json.loads((folder / SESSION_FILE).read_text()) for folder in folders]


def trace_path(root: Path, session_id: str) -> Path:
    """Where the session `session_id` kept in `root` has its trace (tracer.py reads it)."""
    return root / session_id / TRACE_FILE


class Session:
    def __init__(self, directory: Path, meta: dict, messages: list[dict]):
        """Use Session.create() or Session.load(), not this directly."""
        self.dir = directory
        self.meta = meta
        self._messages = messages  # private: only append() may change it, so memory and disk can't drift

    @property
    def messages(self) -> tuple[dict, ...]:
        """The history, read-only. A tuple has no .append(), so the only way to add a message
        is Session.append(), which also writes it to disk."""
        return tuple(self._messages)

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def app(self) -> str:
        """Which app this session works for: its model calls are recorded under this name."""
        # Sessions from before apps were recorded were almost all the CLI's.
        return self.meta.get("app", "orchestra-cli")

    @property
    def symphony(self) -> str | None:
        """The symphony this session belongs to (its sessions live in the symphony's folder), or None."""
        return self.meta.get("symphony")

    @property
    def ephemeral(self) -> bool:
        """An ephemeral session (R5, R25) records nothing and is kept nowhere in orchestra: its folder
        is a temporary one outside ~/.orchestra, removed by discard()."""
        return self.meta.get("ephemeral", False)

    @property
    def agent(self) -> str:
        return self.meta["agent"]

    @property
    def workspace(self) -> Path:
        """The folder this session's tools work in. Fixed at creation, so a resumed session
        keeps working on the same files."""
        return Path(self.meta["workspace"])

    @property
    def folders_dir(self) -> Path:
        """Where a symphony session's commands run: a folder of shortcuts to its named folders
        (the bash tool makes it, shell.py). Not part of the conversation: removed with its scratch."""
        return self.dir / "folders"

    @property
    def config_root(self) -> Path | None:
        """Where this session's agent file lives (None for sessions from before this was recorded)."""
        recorded = self.meta.get("config_root")
        return Path(recorded) if recorded else None

    @property
    def environment(self) -> dict | None:
        """{"name", "version"} of the environment this session was set up with, or None."""
        recorded = self.meta.get("environment")
        return {"name": recorded["name"], "version": recorded["version"]} if recorded else None

    @property
    def environment_variables(self) -> dict[str, str]:
        """The extra variables the session's commands run with, {workspace} filled in.
        Empty without an environment."""
        variables = (self.meta.get("environment") or {}).get("variables", {})
        return fill_workspace(variables, self.workspace)

    @property
    def sandbox_rules(self) -> SandboxRules:
        """What this session's commands may do beyond the workspace, fixed when it was created
        (so editing the environment file later doesn't loosen or tighten an existing session)."""
        environment = self.meta.get("environment") or {}
        if environment and "sandbox" not in environment:
            # Recorded before environments had sandbox rules (2026-10-22): back then every
            # sandboxed command could read uv's Pythons, which these sessions' .venvs rely on.
            return SandboxRules(readable=(Path.home() / ".local" / "share" / "uv",))
        return SandboxRules.from_dict(environment.get("sandbox") or {})

    @property
    def trace_path(self) -> Path:
        """The session's trace: sessions/<id>/trace.jsonl. Every turn appends to it."""
        return trace_path(self.dir.parent, self.dir.name)

    @property
    def next_turn(self) -> int:
        """One past the number of turns the trace has started, however those turns ended."""
        return count_turns(self.trace_path) + 1

    @classmethod
    def create(  # noqa: PLR0913 (each input is a named fact kept about the session)
        cls,
        root: Path,
        agent: str,
        system_prompt: str,
        agent_version: str,
        workspace: Path | None = None,
        environment: Environment | None = None,
        config_root: Path | None = None,
        *,
        app: str,
        symphony: str | None = None,
        ephemeral: bool = False,
    ) -> "Session":
        """Start a new session. The system prompt becomes message 0 and is fixed from here on:
        editing the agent file later doesn't change sessions that already exist.

        `workspace`: an existing folder to work in. None (the default) gives the session its
        own empty folder, sessions/<id>/workspace/, so runs never see each other's files.
        `environment`: what the workspace is set up with. Its name, version, and variables
        are recorded so a resumed session gets the same variables even if the environment
        file has changed since. The variables are stored with "{workspace}" unfilled (see
        environment_variables). None means no environment.
        `config_root`: the folder whose agents/ this session's agent came from, so resuming
        finds the same agent file wherever you resume from.
        `app`: who the session works for (records.py); its model calls are recorded under it.
        `symphony`: the symphony it belongs to, if any; its model calls and tool runs name it.
        `ephemeral`: a session that records nothing (R5); `root` should then be a temporary folder.
        """
        session_id = new_session_id(agent)
        directory = root / session_id
        directory.mkdir(parents=True)  # no exist_ok: a session folder is never reused
        if workspace is None:
            workspace = directory / "workspace"
            workspace.mkdir()
        meta = {
            "id": session_id,
            "app": app,
            "symphony": symphony,
            "ephemeral": ephemeral,
            "agent": agent,
            "agent_version": agent_version,  # what the session started with; each turn's trace has its own provenance
            "workspace": str(workspace.resolve()),
            "config_root": str(config_root.resolve()) if config_root else None,
            "environment": (
                {
                    "name": environment.name,
                    "version": environment.version,
                    "variables": environment.env,
                    "sandbox": environment.sandbox.to_dict(),
                }
                if environment else None
            ),
            "created": _now(),
        }
        session = cls(directory, meta, [])
        session._save_meta()
        session.append({"role": "system", "content": system_prompt})
        return session

    @classmethod
    def load(cls, root: Path, session_id: str) -> "Session":
        """Reopen a saved session. If it was interrupted mid-turn, repair the history first."""
        directory = root / session_id
        meta = json.loads((directory / SESSION_FILE).read_text())
        messages = [json.loads(line) for line in (directory / MESSAGES_FILE).read_text().splitlines() if line]
        session = cls(directory, meta, messages)
        session.repair()
        return session

    def append(self, message: dict) -> None:
        """Add a message to the history, in memory and on disk at once.

        One line per message, written and flushed immediately, like the tracer: a crash
        loses nothing that was already appended.
        """
        self._messages.append(message)
        with (self.dir / MESSAGES_FILE).open("a") as file:
            file.write(json.dumps(message, ensure_ascii=False, default=str) + "\n")

    def discard(self) -> None:
        """Remove an ephemeral session's whole folder: nothing of it is left. Not ephemeral:
        nothing happens (a session that's kept is never deleted this way)."""
        if self.ephemeral:
            shutil.rmtree(self.dir, ignore_errors=True)

    def clear_scratch(self) -> bool:
        """Delete a symphony session's scratch folder (R28): its own workspace/, never a folder it
        was given; and the shortcuts its commands ran among. The conversation and trace stay.
        Returns whether any scratch was deleted."""
        if not self.symphony:
            return False
        shutil.rmtree(self.folders_dir, ignore_errors=True)  # shortcuts only: rmtree never follows them
        own = self.dir / "workspace"
        if self.workspace.resolve() != own.resolve() or not own.exists():
            return False
        shutil.rmtree(own)
        return True

    def _save_meta(self) -> None:
        # Write a temp file, then rename it into place. A rename is atomic: a crash leaves
        # either no session.json or a complete one, never a half-written file.
        path = self.dir / SESSION_FILE
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False))
        os.replace(tmp, path)

    def repair(self) -> None:
        """Answer tool calls left without results, so the history is valid to send again.

        The API rejects a history where an assistant message's tool_calls aren't each
        followed by a tool result. That happens when a turn is interrupted (Ctrl-C, crash)
        after the model asked for tools but before all their results were saved. Only the
        end of the history can be in that state, since results are saved as they arrive.

        load() calls this; so does chat, after a turn is interrupted in the same process.
        Repairing a history that needs nothing does nothing.
        """
        last_call = max((i for i, m in enumerate(self._messages) if m.get("tool_calls")), default=None)
        if last_call is None:
            return

        answered = {m.get("tool_call_id") for m in self._messages if m.get("role") == "tool"}
        for i, message in enumerate(self._messages[:last_call]):
            missing = [c["id"] for c in message.get("tool_calls", []) if c["id"] not in answered]
            if missing:  # can't be fixed by appending: results must directly follow their call
                raise ValueError(f"session {self.id}: message {i} has unanswered tool calls {missing}; history is corrupt")

        for call in self._messages[last_call]["tool_calls"]:
            if call["id"] not in answered:
                self.append({"role": "tool", "tool_call_id": call["id"], "content": INTERRUPTED})


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
