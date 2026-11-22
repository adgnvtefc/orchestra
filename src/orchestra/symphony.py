"""Symphonies: a long-lived folder of sessions, the symphony's own content, and links to
things outside orchestra (requirements R8, R18-R25). General: any app can have them, and
orchestra doesn't know what one is *for* (a contact, a project, a night of building).

On disk:

    ~/.orchestra/<app>/symphonies/<name>/
        symphony.json      name, app, agents (the ones its sessions may run, by name), links, created
        content/           the symphony's own files: last as long as it does, deleted with it
            CONDUCTOR.md   the guide to how this symphony works and what it holds; written by
                           the app at creation, kept current by agents, loaded into every session
            static/        files agents can read but never change; only the app writes them (R27)
        sessions/<id>/     its sessions: the same as any session (session.py), just kept here
        .lock              held by whichever of its sessions is running a turn (R23)

This module owns that layout and symphony.json's format, links included. It reads and
writes files only: starting a session in a symphony is the orchestrator's
(new_conversation(symphony=...)), and what each kind of link is, is links.py's.
"""

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from orchestra import records
from orchestra.links import LinkKind
from orchestra.session import describe_id
from orchestra.tools.base import folder_variable

SYMPHONY_FILE = "symphony.json"
CONTENT_DIR = "content"
CONDUCTOR = "CONDUCTOR.md"
SESSIONS_DIR = "sessions"
LOCK_FILE = ".lock"
STATIC_DIR = "static"  # inside content/

# Told to an ephemeral session in a symphony (R25), after the overview.
EPHEMERAL_NOTE = ("This session is ephemeral: nothing in it is kept or recorded, and you can read everything in "
                  "the symphony but change nothing (every folder and link is read-only to you). Only scratch/ is yours, "
                  "for drafts, and it goes away with the session.")

# What a symphony session's file tools see, by name (R19, R21, R27, R28): (name, writable, what it is).
# The one definition: the orchestrator turns it into the tools' folders, and the overview describes it.
FOLDERS = (
    ("content", True, "the symphony's own files: read and change them"),
    ("static", False, "files you can read but not change (inside content/)"),
    ("sessions", False, "past sessions: each folder has messages.jsonl, the conversation"),
    ("scratch", True, "your own temporary space for drafts: not part of the symphony"),
)
# The overview every session starts with lists at most this many files and past sessions,
# so a symphony with a year of daily sessions doesn't fill the model's context with a list.
MAX_LISTED_FILES = 100
MAX_LISTED_SESSIONS = 20


def symphonies_dir(app: str) -> Path:
    """Where `app`'s symphonies are: ~/.orchestra/<app>/symphonies/."""
    return records.app_dir(app) / "symphonies"


def list_symphonies(app: str) -> list[str]:
    """The names of `app`'s symphonies, sorted. A folder without symphony.json isn't one."""
    root = symphonies_dir(app)
    if not root.is_dir():
        return []
    return sorted(folder.name for folder in root.iterdir() if (folder / SYMPHONY_FILE).is_file())


def apps() -> list[str]:
    """Every app that has a symphonies/ folder, sorted (an app with symphonies may have made no calls yet)."""
    if not records.ORCHESTRA_DIR.is_dir():
        return []
    return sorted(folder.name for folder in records.ORCHESTRA_DIR.iterdir() if (folder / "symphonies").is_dir())


class Symphony:
    def __init__(self, folder: Path, meta: dict):
        """Use Symphony.create() or Symphony.open(), not this directly."""
        self.folder = folder
        self.meta = meta

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def app(self) -> str:
        return self.meta["app"]

    @property
    def agents(self) -> list[str]:
        """The agents this symphony's sessions may run, by name; each session runs one (R22).
        Names, not definitions: where an agent's definition comes from is decided when a
        session starts, so a future agent builder can supply them without changing this."""
        return list(self.meta["agents"])

    def overview(self) -> str:
        """What a session in this symphony starts with (R21): CONDUCTOR.md in full, then the
        symphony's other files and its past sessions, listed but not opened. Read fresh, so each
        new session sees the symphony as it is when it starts.

        Past sessions are listed by id, with the agent and start time the id holds (spelled out
        by session.py, which owns the id's format); this module never reads inside a session's folder.
        """
        files = self.files()
        ids = sorted(path.name for path in self.sessions_dir.iterdir()) if self.sessions_dir.is_dir() else []
        sessions = [f"{session_id} ({describe_id(session_id)})" if describe_id(session_id) else session_id for session_id in ids]
        return "\n".join([
            f"## The symphony {self.name!r}",
            "You're working in a symphony: a long-lived space that many sessions share. Its guide,",
            "CONDUCTOR.md, is below in full; its other files and its past sessions are listed, not opened.",
            "If you change what's in it, keep CONDUCTOR.md current: every session starts with it, so keep it short.",
            "",
            "### CONDUCTOR.md",
            self.conductor.strip(),
            "",
            "### Its folders",
            "If you have file tools, they see these folders; every path starts with one's name (\"content/plan.md\"):",
            *(f"- {name}/: {what}" for name, _, what in FOLDERS),
            "Bash, if you have it, runs in a folder that holds these folders, so the same paths work in a command",
            "(\"cat content/plan.md\"). After a cd they don't: each folder's full path is also in a variable named after it ("
            + ", ".join(f"${folder_variable(name)}" for name, _, _ in FOLDERS) + ").",
            "",
            "### Its links (things outside orchestra it points to)",
            "Open any of them with open_link, if you have it. A folder link is also one of your folders, by its name.",
            *(_link_line(link) for link in self.links),
            *([] if self.links else ["(none yet)"]),
            "",
            "### Its other files (in content/)",
            *_listed(files, MAX_LISTED_FILES, "file", newest_last=False),
            "",
            "### Its past sessions (oldest first)",
            *_listed(sessions, MAX_LISTED_SESSIONS, "earlier session", newest_last=True),
        ])

    @property
    def links(self) -> list[dict]:
        """Its links to things outside orchestra (R18): {"name", "kind", "target", "writable"} each,
        in the order they were added. (Symphonies from before links have none.)"""
        return [dict(link) for link in self.meta.get("links", [])]

    def add_link(self, name: str, kind: LinkKind, target: str, *, writable: bool = False) -> None:
        """Point this symphony at `target`, a `kind` of thing outside orchestra (links.py), called
        `name` from now on. `writable`: a folder link its agents may change, like a coding
        project's folder; every other link is read-only.

        Everything is checked before anything is saved: the name (not a folder's, not another
        link's, not one whose shell variable another already has) and the target (kind.check).
        """
        records.check_name(name, "link name", "jewels")
        taken = {folder for folder, _, _ in FOLDERS} | {link["name"] for link in self.links}
        if name in taken:
            raise ValueError(f"{name!r} is already a folder or link of symphony {self.name!r}")
        if folder_variable(name) in {folder_variable(other) for other in taken}:
            raise ValueError(f"{name!r} would share its shell variable ${folder_variable(name)} with another link or folder")
        if writable and not kind.folder:
            raise ValueError(f"only a folder link can be writable, and {kind.name!r} isn't one")
        link = {"name": name, "kind": kind.name, "target": kind.check(target), "writable": writable}
        self.meta["links"] = [*self.links, link]
        self._save_meta()

    @contextmanager
    def turn_lock(self) -> Iterator[None]:
        """Held while one of its sessions runs a turn, so only one runs at a time (R23); another
        session's turn waits here until it's free. A file lock: if the process dies, the system
        releases it, so a crash never leaves the symphony locked. Works across threads too:
        each call opens the file anew."""
        with (self.folder / LOCK_FILE).open("a") as file:
            fcntl.flock(file, fcntl.LOCK_EX)  # waits; released when the file closes
            yield

    def add_agent(self, agent: str) -> None:
        """Let this symphony's sessions run `agent` too. Adding one that's already there does nothing."""
        records.check_name(agent, "agent", "base")
        if agent not in self.meta["agents"]:
            self.meta["agents"].append(agent)
            self._save_meta()

    @property
    def content_dir(self) -> Path:
        """The symphony's own files. Agents change them with tools; the app can read and
        write them directly, like any folder (R19)."""
        return self.folder / CONTENT_DIR

    def files(self) -> list[str]:
        """Its content files other than CONDUCTOR.md, as paths inside content/ ("static/rules.md"), sorted."""
        return sorted(str(path.relative_to(self.content_dir)) for path in self.content_dir.rglob("*")
                      if path.is_file() and path != self.content_dir / CONDUCTOR)

    def content_file(self, path: str) -> Path:
        """The file at `path` inside content/, as files() names it. FileNotFoundError if there's
        no such file, or if the path leads anywhere outside content/ ("../symphony.json", or a
        shortcut in content/ that points elsewhere)."""
        file = (self.content_dir / path).resolve()
        if not file.is_relative_to(self.content_dir.resolve()) or not file.is_file():
            raise FileNotFoundError(f"symphony {self.name!r} has no content file {path!r}")
        return file

    @property
    def created(self) -> str:
        """When it was created, as an ISO time."""
        return self.meta["created"]

    @property
    def static_dir(self) -> Path:
        """Content agents can read but not change (R27). The app writes here directly."""
        return self.content_dir / STATIC_DIR

    def folder_paths(self, scratch: Path) -> dict[str, Path]:
        """Where each of FOLDERS is, for a session whose scratch folder is `scratch`."""
        return {"content": self.content_dir, "static": self.static_dir, "sessions": self.sessions_dir, "scratch": scratch}

    @property
    def sessions_dir(self) -> Path:
        """Where this symphony's sessions are kept."""
        return self.folder / SESSIONS_DIR

    @property
    def conductor(self) -> str:
        """CONDUCTOR.md as it is now: agents keep it current, so it's read fresh each time."""
        return (self.content_dir / CONDUCTOR).read_text()

    @classmethod
    def create(cls, name: str, *, app: str, agents: list[str], conductor: str) -> "Symphony":
        """A new symphony for `app`. `agents`: the agents its sessions may run, any number
        (more can be added later). `conductor` is the first CONDUCTOR.md: what this symphony
        is for and how to work in it.

        Names are checked before anything is written; an existing symphony is never
        overwritten (FileExistsError).
        """
        records.check_app(app)
        records.check_name(name, "symphony name", "contact-a")
        if isinstance(agents, str):  # agents="base" would otherwise become the agents b, a, s, e
            raise ValueError("agents must be a list of agent names, e.g. ['planner', 'builder']")
        for agent in agents:
            records.check_name(agent, "agent", "base")
        folder = symphonies_dir(app) / name
        folder.mkdir(parents=True)  # no exist_ok: one name, one symphony
        meta = {"name": name, "app": app, "agents": list(dict.fromkeys(agents)),  # in order, without repeats
                "links": [], "created": datetime.now().isoformat(timespec="seconds")}
        (folder / CONTENT_DIR / STATIC_DIR).mkdir(parents=True)
        (folder / CONTENT_DIR / CONDUCTOR).write_text(conductor)
        symphony = cls(folder, meta)
        symphony._save_meta()  # last: symphony.json is what makes the folder a symphony
        return symphony

    @classmethod
    def open(cls, name: str, *, app: str) -> "Symphony":
        """An existing symphony of `app`. FileNotFoundError, listing the ones there are, if not."""
        records.check_name(name, "symphony name", "contact-a")
        folder = symphonies_dir(app) / name
        if not (folder / SYMPHONY_FILE).is_file():
            existing = ", ".join(list_symphonies(app)) or "none"
            raise FileNotFoundError(f"no symphony {name!r} for app {app!r} (its symphonies: {existing})")
        return cls(folder, json.loads((folder / SYMPHONY_FILE).read_text()))

    def _save_meta(self) -> None:
        # Temp file, then an atomic rename: a crash leaves the old symphony.json or the new one, never half of one.
        path = self.folder / SYMPHONY_FILE
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False))
        os.replace(tmp, path)


def _link_line(link: dict) -> str:
    """One link in the overview: what it is, and whether the agent may change it."""
    access = "read and change" if link["writable"] else "read only"
    return f"- {link['name']}: {link['kind']} {link['target']} ({access})"


def _listed(names: list[str], limit: int, noun: str, newest_last: bool) -> list[str]:
    """`names` as "- name" lines, at most `limit` of them, saying how many were left out.
    newest_last: keep the last `limit` (the most recent sessions); otherwise the first."""
    if not names:
        return ["(none yet)"]
    shown = names[-limit:] if newest_last else names[:limit]
    hidden = len(names) - len(shown)
    lines = [f"- {name}" for name in shown]
    if hidden:
        more = f"({hidden} {noun}{'' if hidden == 1 else 's'} not listed)"
        lines = [more, *lines] if newest_last else [*lines, more]
    return lines
