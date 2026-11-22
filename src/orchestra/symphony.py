"""Symphonies: a long-lived folder of sessions, the symphony's own content, and links to
things outside orchestra (requirements R8, R18-R25). General: any app can have them, and
orchestra doesn't know what one is *for* (a contact, a project, a night of building).

On disk:

    ~/.orchestra/<app>/symphonies/<name>/
        symphony.json      name, app, agent (the default for its sessions), created
        content/           the symphony's own files: last as long as it does, deleted with it
            CONDUCTOR.md   the guide to how this symphony works and what it holds; written by
                           the app at creation, kept current by agents, loaded into every session

This module owns that layout and symphony.json's format. It reads and writes files only:
sessions, tools, and links come in later steps.
"""

import json
from datetime import datetime
from pathlib import Path

from orchestra import records

SYMPHONY_FILE = "symphony.json"
CONTENT_DIR = "content"
CONDUCTOR = "CONDUCTOR.md"


def symphonies_dir(app: str) -> Path:
    """Where `app`'s symphonies are: ~/.orchestra/<app>/symphonies/."""
    return records.app_dir(app) / "symphonies"


def list_symphonies(app: str) -> list[str]:
    """The names of `app`'s symphonies, sorted. A folder without symphony.json isn't one."""
    root = symphonies_dir(app)
    if not root.is_dir():
        return []
    return sorted(folder.name for folder in root.iterdir() if (folder / SYMPHONY_FILE).is_file())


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
    def agent(self) -> str:
        """The agent its sessions use unless a session asks for another (R22)."""
        return self.meta["agent"]

    @property
    def content_dir(self) -> Path:
        """The symphony's own files. Agents change them with tools; the app can read and
        write them directly, like any folder (R19)."""
        return self.folder / CONTENT_DIR

    @property
    def conductor(self) -> str:
        """CONDUCTOR.md as it is now: agents keep it current, so it's read fresh each time."""
        return (self.content_dir / CONDUCTOR).read_text()

    @classmethod
    def create(cls, name: str, *, app: str, agent: str, conductor: str) -> "Symphony":
        """A new symphony for `app`. `conductor` is the first CONDUCTOR.md: what this symphony
        is for and how to work in it. `agent` is the default agent for its sessions.

        Names are checked before anything is written; an existing symphony is never
        overwritten (FileExistsError).
        """
        records.check_app(app)
        records.check_name(name, "symphony name", "contact-a")
        records.check_name(agent, "agent", "base")
        folder = symphonies_dir(app) / name
        folder.mkdir(parents=True)  # no exist_ok: one name, one symphony
        meta = {"name": name, "app": app, "agent": agent, "created": datetime.now().isoformat(timespec="seconds")}
        (folder / CONTENT_DIR).mkdir()
        (folder / CONTENT_DIR / CONDUCTOR).write_text(conductor)
        (folder / SYMPHONY_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False))  # last: it's what makes the folder a symphony
        return cls(folder, meta)

    @classmethod
    def open(cls, name: str, *, app: str) -> "Symphony":
        """An existing symphony of `app`. FileNotFoundError, listing the ones there are, if not."""
        records.check_name(name, "symphony name", "contact-a")
        folder = symphonies_dir(app) / name
        if not (folder / SYMPHONY_FILE).is_file():
            existing = ", ".join(list_symphonies(app)) or "none"
            raise FileNotFoundError(f"no symphony {name!r} for app {app!r} (its symphonies: {existing})")
        return cls(folder, json.loads((folder / SYMPHONY_FILE).read_text()))
