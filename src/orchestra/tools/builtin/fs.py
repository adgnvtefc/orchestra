"""Filesystem tools. Paths can't escape the folders they're given.

Without named folders (ToolContext.folders), every path is relative to the workspace. With
them (a symphony session's), every path starts with a folder's name: "content/plan.md".
"""

from pathlib import Path

from orchestra.tools.base import Tool, ToolContext, truncate


def _resolve(ctx: ToolContext, path: str, *, write: bool = False) -> Path:
    """Turn a model-supplied path into an absolute path inside its folder, or raise.

    resolve() collapses ".." and follows symlinks *before* the check, so
    "../../.ssh/id_rsa" and "link_to_home/.ssh" are both caught. The folder is
    resolved too, so a folder reached through a symlink (macOS: /var -> /private/var)
    still contains its own files.

    `write`: the path is about to be written. Folders can sit inside each other, so the most
    specific folder that holds the target decides: "content/static/x" is in static/ (read-only)
    though it came through content/, and "scratch/x" is in scratch/ (writable) though scratch/
    is a session's folder inside sessions/ (read-only).
    """
    if not ctx.folders:
        return _inside(ctx.workspace, path, path, "the workspace", "Use paths relative to the workspace.")
    names = ", ".join(f"{f.name}/" for f in ctx.folders)
    name, _, rest = path.removeprefix("./").partition("/")  # "./content/x" is "content/x"
    folder = next((f for f in ctx.folders if f.name == name), None)
    if folder is None:
        raise PermissionError(f"Path {path!r} doesn't start with one of your folders: {names}")
    full = _inside(folder.path, rest, path, f"{name}/", f"Your folders: {names}")
    if write:
        holders = [f for f in ctx.folders if full.is_relative_to(f.path.resolve())]  # never empty: its own folder holds it
        deepest = max(holders, key=lambda f: len(f.path.resolve().parts))
        if not deepest.writable:
            raise PermissionError(f"Path {path!r} is in {deepest.name}/, which is read-only.")
    return full


def _inside(root: Path, relative: str, asked: str, where: str, hint: str) -> Path:
    """root/relative, resolved, if it stays inside root; PermissionError naming `asked` otherwise."""
    root = root.resolve()
    full = (root / relative).resolve()
    if not full.is_relative_to(root):
        raise PermissionError(f"Path {asked!r} is outside {where}. {hint}")
    return full


def read_file(ctx: ToolContext, path: str) -> str:
    """Return the contents of `path` (relative to the workspace).

    Refuse paths that resolve outside the workspace (think: "../../.ssh/id_rsa").
    """
    full = _resolve(ctx, path)
    try:
        text = full.read_text()
    except UnicodeDecodeError:
        return f"{path} is a binary file and can't be shown as text."
    if not text:
        return f"{path} is empty."
    return truncate(text)


def write_file(ctx: ToolContext, path: str, content: str) -> str:
    """Write `content` to `path` (relative to the workspace), creating parent dirs.

    Same path rule as read_file. Return a short confirmation the model can read.
    """
    full = _resolve(ctx, path, write=True)
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(content)
    return f"Wrote {len(content)} characters to {path}."


READ_FILE = Tool(
    fn=read_file,
    schema={
        "type": "function",                 # always "function"; the only type that exists
        "function": {
            "name": "read_file",            # the name agents list in their .md file
            "description": "Read a text file from the workspace and return its contents.",
            "parameters": {                 # a JSON Schema for the arguments object
                "type": "object",           # arguments are always one object, i.e. keyword args
                "properties": {
                    "path": {               # must match the Python parameter name exactly
                        "type": "string",
                        "description": "Path relative to the workspace, e.g. 'src/main.py'.",
                    },
                },
                "required": ["path"],       # which properties the model must provide
            },
        },
    },
    permission="allow",
)

WRITE_FILE = Tool(
    fn=write_file,
    schema={
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file in the workspace, creating parent directories. Overwrites the file if it already exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the workspace, e.g. 'src/main.py'.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write to the file",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    permission="allow",
)
