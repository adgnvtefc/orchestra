# orchestra

This is a learning project: an agent harness built from scratch, running local models on
Apple Silicon. It runs an agent loop (model ↔ tools) with sessions, traces, environments,
and a macOS sandbox. For how it works inside, see [visual_representation.md](visual_representation.md).

**Using orchestra from another project?** Read [docs/for-apps.md](docs/for-apps.md): how an
app makes model calls through orchestra, and how they're recorded. Why records, sessions,
and traces are split the way they are: [docs/decisions.md](docs/decisions.md).

## Requirements

- **macOS** (the sandbox uses macOS's `sandbox-exec`; on other systems bash runs unsandboxed)
- **[uv](https://docs.astral.sh/uv/)** for Python and dependencies
- **A local model server speaking the OpenAI chat-completions API**, by default oMLX
  at `http://127.0.0.1:8000/v1`, with the model named in the agent file loaded
  (`agents/base.md` uses `Qwen3.8-27B-MLX-8bit`)

## Setup

```bash
uv sync                      # install dependencies
cp .env.example .env         # then put your oMLX API key in .env
uv run orchestra "What is 6 times 7?"
```

`.env` holds:

| Variable | Required | Meaning |
|---|---|---|
| `OMLX_API_KEY` | yes | the model server's API key |
| `OMLX_BASE_URL` | no | default `http://127.0.0.1:8000/v1` |

The agent's commands never see these: bash runs with an allowlisted environment.

## Using it

There are two agent commands. A plain `orchestra "task"` is short for `orchestra run "task"`
(a task that starts with a command's name, like `log` or `chat`, needs the `run`: `orchestra run log the errors`).

```bash
orchestra "task"                       # one task: a new session with one turn, then exit
orchestra chat                         # a conversation: type a task, get an answer, repeat
orchestra chat --resume SESSION_ID     # continue a saved conversation
```

(Inside this repo, prefix with `uv run`, e.g. `uv run orchestra chat`.)

**Where config comes from:** the harness looks for the nearest folder, at or above where you
run it, that has an `agents/` folder (the way git finds `.git`). That folder is the *config
root*: agents come from its `agents/`, environments from its `environments/`. So run it from
this repo (or any folder inside it), or from another project with its own `agents/`, or pass
`--config-root PATH`. From a folder with no `agents/` above it, it tells you so.

### Options

Both `run` and `chat` take these:

| Option | Default | Meaning |
|---|---|---|
| `--agent NAME` | `base` | which agent in `agents/` to run |
| `--config-root PATH` | nearest folder with `agents/` | where `agents/` and `environments/` are |
| `--unattended` | off | never prompt; tool calls that need approval are **declined** |
| `--yes` | off | never prompt; tool calls are **approved**. Only allowed with the sandbox on |
| `--no-sandbox` | sandboxed | run bash commands with your full permissions |
| `--workspace PATH` | a fresh folder | an existing folder for the agent to work in, instead of a new empty one |
| `--environment NAME` | the agent file's | an environment from `environments/` to set the workspace up with, or `none` |

`chat` also takes `--resume SESSION_ID`. A resumed session keeps the agent (read from the
project it was created in, wherever you resume from), workspace, and environment it started
with, so `--agent`, `--config-root`, `--workspace`, and `--environment` can't be used with
it; `--unattended`/`--yes`/`--no-sandbox` can, since they apply per run.

`--unattended` and `--yes` can't be combined. `--yes` with `--no-sandbox` is refused.

### Examples

```bash
# Interactive: you approve each bash command (y/N)
uv run orchestra "Write primes.py that prints the first 10 primes and run it"

# Fully unattended, safe because bash is sandboxed to the session's workspace
uv run orchestra --yes "Create dates.py with a parse_date function, write pytest tests, run them"

# Unattended, no bash at all (file tools still work)
uv run orchestra --unattended "Create notes.md listing three facts about primes"

# Work on an existing folder (the agent can edit its files)
uv run orchestra --workspace ~/projects/some-app "Find and fix the failing test"

# A plain workspace, no Python environment set up
uv run orchestra --environment none "What files are in the workspace?"

# A conversation, continued later
uv run orchestra chat
uv run orchestra chat --resume 2026-10-21T18-55-51_base_66ec

# Capture only the answer in a script (everything else goes to stderr)
answer=$(uv run orchestra --yes "What is 17 * 23? Just the number." 2>/dev/null)
```

### What you see

- **stdout:** the final answer, and nothing else (so scripts can capture it).
- **stderr:** each tool call as it finishes (`[step N] tool(args)` and the start of its
  result), a summary line per turn (`(3 model calls · 2 tool calls · 1,904 prompt tokens,
  650 cached · 4.2s)`), and for one-off runs `session: <id>  trace: trace.jsonl`.
- **Approval prompts** (without `--yes`/`--unattended`): bash asks `allow? [y/N]`. Only `y` approves.
- **In chat:** `/exit`, Ctrl-D, or Ctrl-C at the prompt leaves and prints the resume command.
  Ctrl-C *during* a turn stops only that turn.
- **Errors:** bad arguments exit with code 2 and a usage message.

## Safety

| | Runs without asking | Confined by |
|---|---|---|
| `read_file`, `write_file` | yes | a path check: nothing outside the workspace |
| `bash` | no: asks y/N (or `--yes` / `--unattended`) | the **sandbox** (on by default on macOS) |

The sandbox lets bash commands write only inside the workspace, read nothing in your home
folder except the workspace (plus what the session's environment lists under `sandbox:`,
e.g. uv's Pythons), and use the network only if the environment allows it. You decide
*whether* there's a sandbox (`--no-sandbox`); the environment decides *what's allowed* in it. Details: section 6 of
[visual_representation.md](visual_representation.md).

## Config files

### Agents: `agents/<name>.md`

YAML settings between `---` lines, then the system prompt:

```markdown
---
model: Qwen3.8-27B-MLX-8bit      # required: model name on the server
temperature: 0.6                 # required
max_steps: 20                    # required: model calls per turn before giving up
max_tokens: 1500                 # optional: a cap on each model call; a reply cut off there ends the turn as "cut_off"
tools:                           # optional: tools this agent may use (none if absent)
  - read_file
  - write_file
  - bash
environment: python-dev          # optional: set the workspace up from environments/python-dev.yaml
workspace: ~/scratch/research    # optional: always work in this existing folder
---
You are a helpful AI agent.      # the system prompt (everything below the second ---)
```

- Available tools: `read_file`, `write_file`, `bash`. An unknown name is an error before anything runs.
- A `workspace:` path may use `~` and is relative to this project's root.
- `uv run pytest tests/test_agent_files.py` checks every agent file.

### Environments: `environments/<name>.yaml`

How a session's workspace is set up before the agent starts. Setup runs without approval:
it comes from your config, not the model.

```yaml
description: Python 3.12 virtualenv with pytest     # optional
files: templates/python-dev                          # optional: a folder copied into the workspace (never overwrites)
setup:                                               # optional: commands run in the workspace, in order
  - uv venv --quiet --python 3.12 .venv
  - uv pip install --quiet --python .venv pytest
env:                                                 # optional: extra variables for the agent's commands
  PATH: "{workspace}/.venv/bin"                      #   PATH is prepended to; {workspace} is filled in
  VIRTUAL_ENV: "{workspace}/.venv"
prompt: |                                            # optional: appended to the agent's system prompt
  Your workspace has a Python 3.12 virtualenv in .venv with pytest installed.
sandbox:                                             # optional: what its commands need inside the sandbox
  readable: [~/.local/share/uv]                      #   folders in your home they may read (here: .venv's Python)
  network: false                                     #   outbound internet (default false)
```

Only these keys are allowed (a typo is an error). A workspace already set up with a
different environment is refused, never set up again over the top.

### Project tools: `tools.py`

A project can add its own tools by putting a `tools.py` next to its `agents/` folder that
defines `TOOLS`, a list of `orchestra.tools.Tool` (and, for symphonies, `LINK_KINDS`: its own
kinds of link, a list of `orchestra.links.LinkKind`). The CLI (and `Project.find` / `Project.at`
from Python) load it automatically, so an agent can list those tools by name like built-ins:

```python
# tools.py, in your project's root
from orchestra.tools import Tool

def stock_price(ctx, ticker: str) -> str:
    return lookup_price(ticker)

TOOLS = [Tool(fn=stock_price, permission="allow", schema={"type": "function", "function": {
    "name": "stock_price", "description": "Latest price for a ticker.",
    "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}})]
```

- A tool function takes `ctx` (its workspace, environment, sandbox) first, then the arguments the model sends.
- `permission="ask"` makes the CLI ask y/N before each call (or follow `--yes` / `--unattended`).
- A name already used by a built-in is an error. A broken `tools.py` is reported with its path.
- **`tools.py` is code you trust,** like the agent files: it runs inside the harness (the
  sandbox confines bash only), the way pytest runs a `conftest.py`. Keep it self-contained or
  import installed packages; the project folder isn't added to Python's import path.

## Where things go

Everything orchestra keeps is in `~/.orchestra/`, one folder per app, deliberately outside
this project. The `orchestra` command is the app `orchestra-cli`:

```text
~/.orchestra/
  orchestra-cli/
    log/2026-10-24.jsonl          one record per model call and tool run (below)
    sessions/<id>/                the command's sessions
  jewels/
    log/  sessions/               another app's
  sessions/                       sessions from before they were grouped by app (still resumable)
```

A session:

```text
~/.orchestra/orchestra-cli/sessions/2026-10-21T18-55-51_base_66ec/
  session.json       id, app, agent, agent version, workspace, environment, created
  messages.jsonl     the conversation: every message, never rewritten
  compaction.json    only once the session grew long: what the model is sent in place of
                     the older messages (see "Compaction", next)
  trace.jsonl        the session's history: each turn's start and end, and the ids of its
                     model-call and tool-run records, in order
  workspace/         where the agent works (unless --workspace / workspace: chose another folder)
```

Each turn's `turn_start` records the task, the agent version (a hash of its config), the
approver, and the sandbox. The model calls and tool runs themselves are records in
`~/.orchestra/<app>/log/`: each holds which orchestra code ran (its version, how it was
installed, and its git commit when knowable), and each tool record says who approved it
(`auto-allow`, `auto-deny`, `human-allow`, `human-deny`).

## Compaction: what a long session is sent as

A session sends its whole conversation to the model on every call, so it grows until it no
longer fits. Compaction is what happens then. **It is one rule, the same for every session,
agent and app, and there is nothing to set** (`src/orchestra/compaction.py`):

- **When:** right after a model call that used more than **half of its model's context
  window** (prompt plus completion tokens, as the model server counted them). The window is
  the one the server reports for that model (`max_model_len`: 262,144 tokens for
  `Qwen3.8-27B-MLX-8bit`, so the limit is 131,072).
- **What the model is sent from then on,** in this order:
  1. the system prompt
  2. the session's **oldest 3 messages**
  3. **one summary** of everything between
  4. the **newest 3 messages**, and whatever is added after them
- **The summary** is written by one model call, recorded like any other (its record's
  metadata says `{"compaction": true}`). At the next compaction, the old summary and the
  messages after it become a new summary; the oldest 3 stay the session's first 3.
- **A tool call is never separated from its results** (the model server rejects a result
  without its call), so "3" can be 4 or more at an edge.
- **If what's left is still over the limit,** it is cut by position, oldest first: the oldest
  3 one at a time, then the summary, then the older of the newest messages. The system prompt
  and the newest message are never cut.
- **Nothing is deleted.** `messages.jsonl` keeps every message as it was. Only what the model
  is sent changes, and that is kept beside it in `compaction.json`.

Example: a chat of 400 messages goes over the limit. The model is then sent the system
prompt, messages 1 to 3, a summary standing for messages 4 to 397, and messages 398 to 400.
Message 401 arrives and is sent after those. The session's file still holds all 401.

The trace notes where it happened (a `compaction` event after that model call), and the UI
shows the summary there. A compaction that fails (the summary call errors, or is cut off)
never costs the turn its answer: the trace says so and the next call tries again.

## Recorded model calls, from any app

An app that just needs a model call (no agent, no session) uses `chat()`. Every call is
recorded, in the same function that makes it:

```python
from orchestra import chat

reply = chat(
    app="jewels",                                  # required: who's calling (orchestra's own: "orchestra-<name>")
    model="Qwen3.8-27B-MLX-8bit",                  # required
    messages=[{"role": "user", "content": "something cozy for autumn"}],   # required
    temperature=0.4,                               # optional: temperature, max_tokens, tools
    metadata={"job": job_id},                      # optional: any JSON-storable dict, kept as given
    ephemeral=False,                               # optional: True records nothing at all (reply.id is None)
    keep_images=False,                             # optional: True keeps images sent in the messages in the record
)
reply.content, reply.reasoning, reply.tool_calls, reply.usage, reply.id
```

Each call becomes one line in `~/.orchestra/<app>/log/<day>.jsonl`: the full request,
the full response (reasoning included), token usage, timing, your `metadata`, and which
orchestra code ran. One thing is left out: an image sent inside the messages (a photo someone
uploaded) reaches the model, but the record keeps only a line saying what it was,
`[image/jpeg, 48 KB, not kept]`, unless the call says `keep_images=True`.
A failed call is recorded with its error, then raised. The record
format is described in `src/orchestra/records.py`. Agents' calls are recorded the same way,
under the app passed to `new_conversation`. The full guide for apps: [docs/for-apps.md](docs/for-apps.md).

## Asking Claude instead of the local model

A model named `claude:<model>` is answered by Claude, through the `claude` command (Claude Code)
installed on this Mac. Sign it in once, in a terminal: `claude auth login`.

```python
reply = chat(app="jewels", model="claude:sonnet", messages=[
    {"role": "system", "content": "Answer in one paragraph."},
    {"role": "user", "content": "What changed in the latest Python release?"},
])
```

- **It isn't local.** The prompt goes to Anthropic, and the call counts against the Claude plan the
  command is signed in to. It's never a default: only a model starting with `claude:` goes there.
- **Claude can only chat and read the web** (search, and opening a page). It has no other tools and
  none of this Mac's Claude Code setup, so it can change nothing. This is checked after every call.
- **Text only.** `temperature`, `max_tokens`, images, and a conversation with tool calls in it are
  refused with `orchestra.providers.claude_cli.NotSupported`.
- **It can use your tools, if you run them:** `chat(..., tools=[...], run_tool=fn)`. Claude calls a tool
  during the call, and `fn(call, parent)` runs it and returns the result as text (`call` looks like one
  of `reply.tool_calls`; `parent` is this call's record id). Given tools, Claude doesn't get web search
  too unless you say `web=True`. Without `run_tool`, `tools` is refused.
- **A conversation works:** earlier messages are written into the prompt, in order. Append
  `reply.messages` (not just `reply.message`) to yours, and what Claude looked up or read with your tools
  is in it too.
- **An agent can run on it,** in a symphony too: `model: claude:sonnet` and `temperature: null` in its
  file. Claude calls the agent's tools and orchestra runs them, under the same rules as for the local
  model, so the file's `tools:` list is what Claude can do: list only `read_file` and `open_link` and it
  can change nothing. `web: true` adds web search. A symphony can mix agents on Claude and on the local model.
- **The gateway takes it too:** `"model": "claude:sonnet"` in the body. Its model list includes
  `claude:haiku`, `claude:sonnet`, `claude:opus` and `claude:fable`. An OpenAI client that sends
  `temperature` or `max_tokens` by default gets a 400 saying so: leave them out for Claude.
- **What it looked up is kept:** `reply.ran` lists each search and each page it opened, in order, as
  `{"tool", "input", "result", "failed"}`. The record holds the same list (`response.ran`), and the UI's
  page for the call shows it before the answer.
- The rest of the record is the same as any call's. `usage` counts tokens the same way, and `usage.server`
  holds Claude Code's own account, including what the call would cost at list price (`total_cost_usd`).

## The gateway: recorded calls from any app, in any language

`orchestra gateway` serves the same `chat()` over HTTP, in the model server's own format
(OpenAI chat completions). An app points its base URL at it, with its name in the path,
and every call it makes is recorded under that name, with no orchestra code in the app:

```bash
uv run orchestra gateway                 # http://127.0.0.1:8001 (or $PORT, or --port N)
```

```python
client = OpenAI(base_url="http://127.0.0.1:8001/textbot/v1", api_key=OMLX_API_KEY)   # any OpenAI client
```

It also runs **symphony sessions** for apps that can't use orchestra as a library: open a
symphony, start a session, take a turn, add a note with no model call
(`POST /<app>/symphonies...`; `src/orchestra/hosting.py`, and `docs/for-apps.md` for the calls).
The session's turn, and the app's `tools.py`, run inside the gateway's process.

| | |
|---|---|
| **Port** | `8001` (`$PORT`), on `127.0.0.1` only: this Mac, not the network |
| **Endpoints** | `POST /<app>/v1/chat/completions`; `POST /<app>/ephemeral/v1/chat/completions` (recorded nowhere, not even in the gateway's log); `GET /<app>/v1/models` (the server's list, not recorded); `GET /health` → `ok`, or `issues: ...` after a call failed; `GET /api/tile` → today's numbers as JSON, for monitor-hub |
| **Key** | the model server's own (`OMLX_API_KEY`), so it lets in exactly who oMLX would |
| **Request** | `model`, `messages`, and optionally `temperature`, `max_tokens`, `tools`; `metadata` (kept with the record, not sent to the model); `stream` only `false`. Anything else is refused (400), never silently dropped |
| **Response** | the model server's, unchanged; the record's id in the `X-Orchestra-Record` header |
| **Errors** | the server's own (same status; a 200 that holds only an error becomes a 500); 502 if it can't be reached, 504 if it timed out |
| **Data** | none of its own: calls are records in `~/.orchestra/<app>/log/`, like `chat()`'s |

Set the gateway's URL only in the apps that should use it, never in orchestra's own `.env`
(which some apps also read): the gateway would then be forwarding to itself, so it refuses to start.

**Always on** (it should be: an app whose calls go through it fails if it's down):

```bash
launchd/install.sh             # starts it now and at every login; restarts it if it stops
```

The LaunchAgent (`com.hanmo.orchestra-gateway`) runs `uv run orchestra gateway` in
`~/projects/harness` with `PORT=8001`, and logs each request (method, path, status; never
content) to `~/.orchestra/orchestra-gateway/gateway.log`. The script also makes `~/.orchestra`
owner-only. monitor-hub watches it (port 8001 in its `SERVICES`).

`/health` needs no key and says whether the gateway is doing its job: `ok`, or
`issues: the last call failed with a 502` (any 5xx) until a call works again. Only the status is
kept, nothing from the call. Refused requests (4xx) and ephemeral calls don't change it.

`/api/tile` needs no key either. It's what monitor-hub's orchestra tile shows: today's model calls,
how many failed or were cut off, tokens, model time, which apps called and when, and when the newest
record was. Numbers, app names and times only. monitor-hub draws from this shape
(`records.day_summary`), so changing it means changing the hub's `web/orchestra/mini.js`.

## Reading the records: `orchestra log`

```bash
uv run orchestra log                       # one line per app: calls, errors, cut off, tokens, model time, days
uv run orchestra log jewels                # jewels' totals, then its latest 20 records (--limit N)
uv run orchestra log --show chat_2026-11-21T04-44-46_0be449    # one record, whole (from any app)
```

```text
better-pixels            4,163 calls · 1 error · 6 cut off · 891K tokens in (1,618 cached), 801K out · 12h 22m · 2026-11-13 to 2026-11-14
jewels                   494 calls · 2 cut off · 84K tokens in (14K cached), 120K out · 1h 4m · 2026-10-25 to 2026-11-21
```

It only reads `~/.orchestra/<app>/log/`; ephemeral calls aren't there to read.

## Seeing it in a browser: `orchestra ui`

```bash
uv run orchestra ui          # then open http://127.0.0.1:8002  (--port N, or $PORT)
```

A web page that shows what orchestra holds: every app with its totals, and an app's latest
calls (what was asked, tokens, time, and whether it failed or was cut off). Click a call to
open it: everything that was sent, the model's thinking and answer, and the record as stored.
The Sessions tab lists an app's sessions; a session's page shows it turn by turn: what was
asked, then each model call and tool run in the order they happened. The Symphonies tab lists
its symphonies; a symphony's page shows its `CONDUCTOR.md`, its content files (click one to
read it), its links, and its sessions.
It only shows: it starts nothing and changes nothing. `/health` answers `ok`.

It reads `~/.orchestra/` each time a page is opened, so it's always current. There's no
JavaScript and nothing is loaded from anywhere else.

## Using it from Python, with your own tools

Another project (or a script) can drive the harness directly and add its own tools,
without changing anything here. Tools are `Tool` objects: a function taking the context
first, its JSON schema (what the model sees), and a permission. Agents list them by name.

```python
from pathlib import Path
from orchestra.config import Project
from orchestra.orchestrator import new_conversation
from orchestra.policy import approve_all
from orchestra.tools import Tool

def weather(ctx, city: str) -> str:
    return f"sunny in {city}"

WEATHER = Tool(
    fn=weather,
    schema={"type": "function", "function": {
        "name": "weather", "description": "Today's weather in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    permission="allow",
)

# The project: where agents/ and environments/ are, plus its tools: the ones in its tools.py
# (loaded automatically) and any passed here. Project.find walks up from a folder;
# Project.at(Path(...), [WEATHER]) names the folder directly.
project = Project.find(Path.cwd(), extra_tools=[WEATHER])

conv = new_conversation(
    "forecaster",                         # agents/forecaster.md, with `tools: [weather]`
    app="weather-app",                    # required: who this is for; its model calls are recorded under it
    project=project,                      # optional: default is Project.find(Path.cwd())
    approver=approve_all,                 # optional: default is deny_all; approve_all needs the sandbox (on by default)
)
print(conv.turn("What's the weather in Paris?").answer)
print(conv.turn("And tomorrow?").answer)  # same session: it remembers the first turn
```

An extra tool can't reuse a built-in tool's name (that's an error, not a replacement).

As a library, the harness only *reads* `OMLX_API_KEY`/`OMLX_BASE_URL` from the environment;
loading a `.env` file is the CLI's job, so set them however your program likes. A missing
key raises `orchestra.providers.MissingAPIKey`, an ordinary exception your program can catch.
`resume_conversation(session_id, project=project)` continues a saved session (its agent file
always comes from the folder the session was created in).

## Exceptions and flags

- **An agent on Claude isn't stopped by `max_steps`:** its whole turn is one model call, and Claude Code
  decides how many tools to call inside it. The 600-second limit on the call is the only stop.
- **An agent on Claude is re-sent everything it read, every turn,** as a local agent is: a long session
  in a symphony with big files sends them to Anthropic again each turn. (A long conversation is compacted first: see "Compaction".)
- **Writing and `bash` for an agent on Claude have been run once with the real model** (a write to
  `content/`, one sandboxed command). The rules are the same code as for a local agent. A tool that waits
  for a person's approval holds Claude's call open while it waits.

- **While Claude uses your tools, they're reachable on this Mac:** for the length of that one call a
  small server listens on `127.0.0.1`. Every request needs a secret made for that call, kept in a
  file only this user can read. Another program running as you could read that file while the call runs.
- **A Claude call with tools uses a narrower switch to shut out this Mac's Claude Code setup**
  (`--setting-sources ""` instead of `--safe-mode`, which would also shut out the tools). It reads no
  settings files, so no hooks, plugins or connectors load; the check after the call covers tools and
  tool servers, not everything else that switch might miss.

- **Claude calls leave this Mac** (`model="claude:..."`): the prompt goes to Anthropic. Everything else
  in orchestra is local. An app only gets Claude by naming it.
- **A Claude call's lock-down is checked after the call, not before:** the command is started with only
  the two web tools, and orchestra then reads what it says it started with. If a future version of the
  command ignored those switches, the call would already have run by the time orchestra refused its answer.
- **What Claude reads on the web can steer it.** It can't change anything on this Mac, but a page it opens
  could talk it into opening another address with part of the prompt in it. Don't send it secrets.
- **The `claude` command's sign-in is separate from the desktop app's,** and it can expire: a call then
  fails with the command's own message (`claude auth login`). An always-on program needs
  `claude setup-token` and `CLAUDE_CODE_OAUTH_TOKEN` in its environment.

- **The gateway is this Mac only** (`127.0.0.1`), not the tailnet: every app that uses it runs
  here. Opening it wider would need its own decision.
- **The UI has no sign-in and is this Mac only** (`127.0.0.1`): it shows every prompt and answer, so
  anyone who can open a browser on this Mac can read them. It refuses requests addressed to any
  other name. Opening it to the tailnet (to read it from a phone) would need a sign-in first.
- **The UI doesn't show sessions from before apps** (the 38 in `~/.orchestra/sessions/`, from October):
  they belong to no app and have the old one-file-per-turn traces.
- **The UI isn't always on, on purpose:** it has no sign-in, so left running it would show every prompt
  and answer to any account or program on this Mac, which locking `~/.orchestra` is meant to stop. It's
  started by hand (`orchestra ui`). monitor-hub's tile gets its numbers from the gateway instead.
- **The always-on gateway can't reach Claude yet:** launchd starts it with a bare `PATH`, where the
  `claude` command isn't found, so `claude:<model>` isn't in its model list and such a call through it
  fails (found 2026-12-14, right after installing). `chat()` inside an app's own process isn't affected.
  Fixing it means the command's folder on the plist's `PATH`, and a sign-in that lasts (the flag above).
- **`/api/tile` and `/health` on the gateway need no key:** any program on this Mac can read today's
  counts and app names (nothing from a call).
- **Images in a session's saved conversation are kept:** records leave images out, but an agent session
  re-sends its whole conversation each turn, so `messages.jsonl` has to hold any image in it. No app
  sends images in a session today.
- **Images recorded before 2026-11-22 are still there:** better-pixels' log holds 4,031 of them (about
  10 MB). From now on its images aren't kept either, unless its calls say `keep_images=True`.
- **The model server keeps its own prompt cache** (`~/.omlx/cache`, up to 50 GB): not the image, but
  the model's internal state after reading a prompt. Its log (`~/.omlx/logs`) doesn't hold request
  content (checked with a real image call).
- **No catseye events:** the gateway and `chat()` aren't used by people directly, and every
  call is already recorded in `~/.orchestra/`, in more detail than an event could hold.
- **`~/.orchestra` was readable by other accounts** (folder `755`, records `644`) until
  `launchd/install.sh` makes it `700`. Records hold every prompt and answer, texts included.
  New day files are created `600` (owner-only); existing ones keep their mode.
- **The gateway doesn't stream yet** (`stream: true` is refused with a 400). No app needs it today.
- **A call that times out is retried** (the SDK's default), so a stuck call takes up to about
  30 minutes to fail. Open question Q10 in `docs/requirements.md`.
- **Compaction's limits:**
  - *Thinking counts.* "Used" includes the tokens a model spent thinking, which aren't sent
    back, so a session compacts a little earlier than its size alone would make it.
  - *"Still too long" is a rough measure:* 3 characters to a token, with no tokenizer, so it
    errs towards cutting. It only matters when single messages are huge.
  - *Claude's window is a fixed floor* (200,000 tokens): the `claude` command doesn't report one.
  - *A model the server reports no window for is never compacted.*
  - *The call after a compaction is slower:* the server's prompt cache no longer matches from
    the summary on.
  - *What a summary leaves out is gone for the model* (not from the file). Only the oldest 3
    and newest 3 messages are kept word for word.
- **Model calls that bypass orchestra:** chaos (its own client). textbot's stopped on 2026-12-18:
  each person's chat is a session in their symphony, run by the gateway.
- **In a symphony session, a folder path stops working in bash after a `cd`:** bash runs in a folder of
  shortcuts to the session's folders, so `content/plan.md` works as it does for the file tools, but
  after `cd code` a `../content/plan.md` doesn't (a shortcut's `..` is the real folder's parent). Each
  folder's full path is in a variable for that: `$CONTENT/plan.md`.
- **One test is flaky** (`test_unique_within_a_second`, about 1 run in 50): it makes 50 session ids
  in one second, and 4 hex characters of randomness repeat that often. In real use, two sessions
  of the same agent started in the same second collide about once in 65,000 (the second fails to
  start rather than overwrite the first). Not fixed yet.
- **Exempted from hotel's rules,** each on its own line with the reason (`# noqa`):
  - *Seven functions take more than five inputs:* `chat()` (14), `Session.create()` (10),
    `new_conversation()` (9), the symphony page (9), `records.start()` (6), `seatbelt_profile()` (6)
    and `_run_during()` (6). hotel's limit says a function with that many inputs is too big to
    explain. They were exempted, not redesigned: changing `chat()` changes every app that calls it.
  - *Two exception names don't end in `Error`:* `MissingAPIKey` and `NotSupported`. The guide for
    apps names them, so an app may catch them.
  - *One test takes six fixtures* and uses each.
- **hotel doesn't run the tests that need the real model** (`uv run pytest -m live`): it has no
  tier for them yet.

## Development

```bash
hotel test                    # everything below except the live tests: hotel's rules for Python, the test suite, and the secrets check
uv run pytest                 # the test suite alone (no model needed; never touches real folders)
uv run pytest -m live         # also run real tasks against the model server
```

[hotel.toml](hotel.toml) lists what `hotel test` runs. hotel is the test runner shared by the
apps on this Mac (`~/projects/hotel`): its Python rules (no bare numbers in comparisons, no
unused code, nothing too big to explain) and its secrets check (no key, phone number, email
address or home-folder path in the repo) are the same for every app.

## Changelog
- 12/18: orchestra is on hotel: `hotel test` runs hotel's Python rules, the test suite and the secrets check, and all three pass. The sandbox test that had failed since November passes: a sandboxed `python3` or `git` no longer prints a cache error on every call.
- 12/18: compaction. A session that grows past half its model's context window is sent as the system prompt, its oldest 3 messages, a summary, and its newest 3. Nothing is deleted. One rule for every session, nothing to set.
- 12/15: the gateway runs symphony sessions for apps over HTTP (subroutiner is the first), a note can be added to a session with no model call, a tool is told its session and symphony, an agent file can cap its model calls with `max_tokens`, and a cut-off reply ends a turn as "cut_off" with no answer.
- 10/25: added a lot of tracking updates. roll back if bad.
- 10/22: added functionality to import harness as library to external projects. NOTE: functionality as library has not been explicitly human tested yet. NOTE 2: TO NUKE CHANGES ROLLBACK TO LAST NON LIBRARY RELATED COMMIT.
- 10/21: added sessions, traces, chats, refactors for scalability
- 10/7: small refactor for scalable design in tools. added tests (fully ai generated, trusting that they work)
- 10/6: got harness running with minimal features. can answer simple queries.
