"""Link kinds: what a symphony's link points to, and how it's read (requirement R18).

A link is a symphony's pointer to something that lives outside orchestra: a project folder,
a file, a message thread. The symphony stores the link (symphony.py: name, kind, target);
the link's *kind* says what its target is and how an agent reads it:

    folder   a folder, which the agent's file tools and bash also see under the link's name
             ("jewels/src/app.py", $JEWELS); writable only if the link says so
    file     one file, read whole

An app adds kinds the way it adds tools: LINK_KINDS in its project's tools.py, or
Project.at(root, extra_link_kinds=[...]) (config.py). E.g. a message thread whose reader asks
the app's own database:

    THREAD = LinkKind("imessage", check=str, read=lambda handle: my_db.recent_messages(handle))

This module knows nothing about symphonies; it only says what each kind of target is.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from orchestra.tools.base import truncate


@dataclass(frozen=True)
class LinkKind:
    name: str
    # The target as an app gives it -> as it's stored. Raises ValueError if it isn't one of these
    # (checked when the link is added, so a typo fails then, not when an agent opens it).
    check: Callable[[str], str]
    # The stored target -> the text an agent sees when it opens the link. Never raises: a target
    # that's gone is described, since what a link points to can change or disappear.
    read: Callable[[str], str]
    # Whether the target is a folder the file tools and bash see under the link's name.
    folder: bool = False


def _check_folder(target: str) -> str:
    path = Path(target).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"{target!r} isn't a folder")
    return str(path)


def _read_folder(target: str) -> str:
    path = Path(target)
    if not path.is_dir():
        return f"The folder {target} isn't there any more."
    names = sorted(f"{p.name}/" if p.is_dir() else p.name for p in path.iterdir())
    return truncate("\n".join(names)) if names else f"The folder {target} is empty."


def _check_file(target: str) -> str:
    path = Path(target).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{target!r} isn't a file")
    return str(path)


def _read_file(target: str) -> str:
    path = Path(target)
    if not path.is_file():
        return f"The file {target} isn't there any more."
    try:
        return truncate(path.read_text()) or f"The file {target} is empty."
    except UnicodeDecodeError:
        return f"The file {target} is binary and can't be shown as text."


FOLDER = LinkKind("folder", _check_folder, _read_folder, folder=True)
FILE = LinkKind("file", _check_file, _read_file)
BUILTIN_LINK_KINDS = (FOLDER, FILE)


def available_link_kinds(extra: Sequence[LinkKind] = ()) -> dict[str, LinkKind]:
    """The built-in kinds plus `extra` (an app's own), by name. A name used twice is an error."""
    kinds: dict[str, LinkKind] = {}
    for kind in (*BUILTIN_LINK_KINDS, *extra):
        if kind.name in kinds:
            raise ValueError(f"two link kinds are named {kind.name!r}")
        kinds[kind.name] = kind
    return kinds
