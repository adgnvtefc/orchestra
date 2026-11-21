# orchestra: where it stands, and where it's going

A snapshot as of **2026-10-29** (commit `40020b1`). **Direction and order of work changed 2026-11-21; see [requirements.md](requirements.md).** The living versions of the lists here are
[requirements.md](requirements.md) (what we build against) and [decisions.md](decisions.md)
(why things are the way they are).

---

## What orchestra is

A personal Python library and command-line tool for using local models (served by oMLX on a
Mac Studio) from my other apps. It does two jobs:

1. **Keeps a record of every model call** any of my apps makes: the full request, the full
   response including the model's reasoning, token usage, timing, and the app's own notes.
   Complete enough to train on later.
2. **Runs agents:** a model in a loop with tools (read and write files, run shell commands),
   with conversations that can be resumed, and approval for risky tools.

---

## Today

### The pieces

| Layer | Modules | ~Lines | State |
|---|---|---|---|
| **Model service** | `providers/omlx.py` (client, `send`), `calls.py` (`chat()`), `records.py` | ~230 | Clean, recent. Only the provider knows the server or holds a client. |
| **Agents** | `agent.py` (the loop), `session.py`, `tracer.py`, `orchestrator.py`, `config.py`, `policy.py`, `tools/toolset.py` | ~830 | Works; assumes every session owns a folder. |
| **Coding features** | `sandbox.py`, `environment.py`, `tools/builtin/` (file and bash tools) | ~400 | Works; the sandbox has known holes (below). |
| **Command line** | `interfaces/cli.py` | ~185 | `orchestra "task"`, `orchestra chat`, `--resume`. |

About 1,800 lines of code in total. 663 tests (100% coverage) plus 4 live tests against the real model.

### Where data goes

```text
~/.orchestra/<app>/
  log/<day>.jsonl          records: one line per model call and per tool run
  sessions/<id>/
    session.json           app, agent, agent version, workspace path, environment
    messages.jsonl         the conversation: what the model sees next
    trace.jsonl            the session's history in order: turn start/end + record ids
    workspace/             a folder for the agent's tools (created for every session)
~/.orchestra/sessions/     sessions from before data was grouped by app (still resumable)
```

- **Records** hold the content. A model call record has the request and response; a tool record
  has its result, its timing, and who approved it (`auto-allow`, `auto-deny`, `human-allow`,
  `human-deny`).
- **Traces** hold only references to records, plus facts no record has: the task, approver,
  sandbox, and how each turn ended.
- **Sessions** hold the current state, so a conversation can continue.

### Who uses it

| App | How | Status |
|---|---|---|
| **orchestra's own command line** | agents, as `orchestra-cli` | working |
| **jewels** (puzzle picture generator) | one model call per request, through an agent | working: 43 real calls recorded, no errors |
| **chaos** (nightly app builder) | doesn't: it has its own loop, model calls, sandbox, and logs | the biggest model user isn't recorded yet |

### Known problems

1. **Every session gets a folder, even without tools.** jewels' agent has no tools and has left
   43 empty folders.
2. **One conversation per session, with nothing above it.** There's no way to group related
   conversations (one contact's chats, one project's tasks) or share anything between them.
3. **The sandbox has five open holes:** launching apps, AppleScript driving other apps,
   signalling other processes, DNS lookups, and (the opposite problem) blocked localhost.
   So unattended `--yes` runs aren't actually safe, though the README says they are.
4. **`chat()` is bare:** no retries, no timeout of its own, no `max_tokens` from agent files, no
   warning when a reply is cut off. chaos needs these before it can use it.
5. **Nothing reads the records back** except opening the files.
6. **Smaller:** the record format is written in three files; the test suite is large and breaks
   in bulk when a format changes.

---

## Where it's going

### Three entry points; enter at any of them

```text
symphony   a group of sessions + what they share (agent, folder, later notes)   never ephemeral
   │ uses
agent      one session = one conversation; tools if its agent has them         can be ephemeral
   │ uses
chat       one model call                                                      can be ephemeral
```

```python
reply = chat(app="jewels", model=..., messages=[...])                          # just a model call
conv  = agent("texting", app="textbot");  conv.turn("hi")                      # an agent, no symphony
mom   = symphony("mom", app="textbot", agent="texting");  mom.session().turn("hi")
```

- Each layer uses only the one below it. Nothing requires going higher than you need: an app
  that wants one model call never touches sessions; an app that wants an agent never touches
  symphonies.
- A one-shot agent task is `agent(...).turn(task)`; the same object handles multi-turn.

### Symphonies

A symphony is an app's group of related sessions, plus what they share.

| App | A symphony is | Its sessions are | Shared |
|---|---|---|---|
| textbot (planned iMessage bot) | one contact | each day's conversation | later: notes about the person |
| coding | one project | each task | the workspace |
| chaos | one night | each shift session | the app being built, its plan and progress files |

To start, a symphony shares its **agent** and **folder**. Shared notes (a texting bot's memory,
chaos's lessons) come later, when an app needs them.

### Ephemeral chats and sessions

An ephemeral chat or session **leaves no record in orchestra**: no log lines, no session files,
no trace, and no scratchpad afterwards. Its conversation and trace live in memory only; live
display still works. What it changes in a real workspace stays, because that's the work itself.
A deliberate, opt-in exception to "every call is recorded". An ephemeral session may run
inside a symphony; symphonies themselves are never ephemeral.

### Workspaces and scratchpads

| | Lives | Created or deleted by orchestra? | Example |
|---|---|---|---|
| **Workspace** | anywhere *outside* `~/.orchestra`: a project meant to last | never; only referred to by path | `~/projects/jewels` |
| **Scratchpad** | *inside* `~/.orchestra`: work with no real home | yes: made when needed, removed with its owner | the folder a one-off task writes `primes.py` into |

- An agent **without tools gets neither**.
- **Coding is tools bound to a folder**, workspace or scratchpad. A conversation only knows it has
  a list of tools; it never owns or creates a folder. So a texting agent can be given coding
  tools (or hand coding off to a separate coding session) without anything special.

### The new layout

```text
~/.orchestra/<app>/
  log/<day>.jsonl                      records (unchanged)
  sessions/<id>/                       standalone agent sessions
    scratchpad/                        only if its agent has tools and no workspace was given
  symphonies/<name>/
    symphony.json                      agent; folder (a workspace path, or its own scratchpad)
    scratchpad/                        only if it has no workspace and its agent has tools
    sessions/<id>/
```

---

## The plan

One small, verified step at a time, **one commit each**, with requirements.md and the
diagrams updated in the same commit.

1. **jewels onto `chat()`:** it only ever needed one model call. After this, nothing outside
   orchestra depends on sessions, so they can be reshaped freely.
2. **Scratchpads:** agents without tools get no folder; the default folder becomes a scratchpad.
3. **Ephemeral:** `chat(ephemeral=True)` first, then ephemeral sessions.
4. **Symphonies.**

After that, roughly in order:

- **Shared notes in symphonies,** when the texting bot needs memory.
- **The texting bot** (iMessage, once its Apple ID is approved): its own small project using
  orchestra, with one symphony per contact.
- **A sturdier `chat()`**, then **chaos onto `chat()`**: the step that makes "every model call is
  recorded" true.
- **`orchestra log`:** list records, show a session's trace with its records filled in, totals by app.
- **The sandbox:** the three verified fixes, a self-test before every `--yes` run, and a decision
  on app launching and AppleScript (refuse on the host, or move to a container).
