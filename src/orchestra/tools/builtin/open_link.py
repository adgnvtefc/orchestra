"""open_link: open one of a symphony's links by name (requirement R18)."""

from orchestra.tools.base import Tool, ToolContext


def open_link(ctx: ToolContext, name: str) -> str:
    """What the link called `name` points to, read by its kind: a folder's listing, a file's text,
    a message thread's messages. An unknown name raises, naming the links there are."""
    for link in ctx.links:
        if link.name == name:
            return link.read()
    names = ", ".join(link.name for link in ctx.links) or "none"
    raise ValueError(f"no link {name!r} (links: {names})")


OPEN_LINK = Tool(
    fn=open_link,
    schema={
        "type": "function",
        "function": {
            "name": "open_link",
            "description": "Open one of the symphony's links by name and see what it points to: a folder's listing, "
                           "a file's text, or whatever that kind of link holds.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "The link's name, as the symphony lists it."}},
                "required": ["name"],
            },
        },
    },
    permission="allow",  # reading only; what a link may hold was the app's choice
)
