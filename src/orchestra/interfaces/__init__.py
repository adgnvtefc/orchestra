"""Interfaces: where a human or another program reaches the harness. They drive the
orchestrator or read what it kept; nothing imports them.

    cli.py      the terminal: `orchestra "task"`, `orchestra chat`, `--resume`, and the y/N approver
    gateway.py  HTTP for other apps: the chat layer as an OpenAI-style endpoint
    ui.py       a web page that shows what orchestra holds (show-only); pages.py is its HTML
    wording.py  how counts, tokens and durations are written, for all of the above

An interface supplies the approver (how "ask" tools get a human's answer) and decides
how to show what happens. The orchestrator never reads from or prints to anything.
"""
