"""Hosting: symphony sessions run here, inside the gateway, for an app that can't use orchestra
as a library (another language, or an older Python). The app sends a message; the session's
turn runs in this process; the answer goes back. One function per request:

    open_symphony   make the app's symphony if it isn't there yet
    start           a new session in it, and its first turn
    turn            one more turn of a session
    note            a message added to a session without a turn (Conversation.note)

The app says where its agents/ folder (and tools.py) is when it starts a session, as it would
with Project.at() as a library; the session remembers it. That folder's tools.py runs in this
process, so only someone who holds the model server's key can name one (the gateway checks it).

Nothing here speaks HTTP: the gateway turns a ValueError into a 400 and a FileNotFoundError
into a 404.
"""

from pathlib import Path

from orchestra.config import Project
from orchestra.orchestrator import Conversation, find_session, new_conversation, resume_conversation
from orchestra.session import Session
from orchestra.symphony import Symphony, list_symphonies


def open_symphony(app: str, name: str, agents: list[str], conductor: str) -> dict:
    """The app's symphony `name`, made now if it isn't there. One that exists is left as it is,
    except that agents it doesn't have yet are added."""
    if name in list_symphonies(app):
        symphony = Symphony.open(name, app=app)
        for agent in agents:
            symphony.add_agent(agent)
        return {"name": name, "created": False}
    Symphony.create(name, app=app, agents=agents, conductor=conductor)
    return {"name": name, "created": True}


def start(app: str, name: str, agent: str, project: str, message: str) -> dict:
    """A new session of `agent` in the symphony, and its first turn. `project`: the full path of
    the app's folder, the one that holds agents/."""
    root = Path(project)
    if not root.is_absolute() or not (root / "agents").is_dir():
        raise ValueError(f"project must be the full path of a folder that has agents/ in it, not {project!r}")
    conversation = new_conversation(agent, app=app, project=Project.at(root), symphony=Symphony.open(name, app=app))
    return _turn(conversation, message)


def turn(app: str, name: str, session_id: str, message: str) -> dict:
    """One more turn of a session that already exists."""
    return _turn(_resume(app, name, session_id), message)


def note(app: str, name: str, session_id: str, text: str) -> dict:
    """Add a message to a session without running a turn."""
    conversation = _resume(app, name, session_id)
    conversation.note(text)
    return {"session": conversation.session.id}


def _turn(conversation: Conversation, message: str) -> dict:
    """Run the turn. `outcome` is the trace's: "answered", or why there's no answer to use
    ("max_steps", "cut_off")."""
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be some text")
    try:
        result = conversation.turn(message)
    finally:
        conversation.end()  # its scratch is cleared; the session itself stays and can take more turns
    return {"session": conversation.session.id, "answer": result.answer, "outcome": result.summary["outcome"]}


def _resume(app: str, name: str, session_id: str) -> Conversation:
    """The session, only if it is one of this app's, in this symphony: an app can't reach
    another app's sessions by knowing an id."""
    root = find_session(session_id)
    if root is not None:
        session = Session.load(root, session_id)
        if session.app == app and session.symphony == name:
            return resume_conversation(session_id)
    raise FileNotFoundError(f"no session {session_id!r} in symphony {name!r} of {app!r}")
