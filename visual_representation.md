# How orchestra works

A picture of the agent as it exists today, kept up to date as the code changes.
Diagrams are [Mermaid](https://mermaid.js.org/), which GitHub renders automatically.

**Last updated:** 2026-11-22, ephemeral sessions: nothing kept, nothing recorded; in a symphony, nothing changed (section 13)

---

## 1. The big picture

One command builds everything the agent needs, then hands it over. The orchestrator
wires things together; the agent loop does the work; every tool call passes through
one checkpoint.

```mermaid
flowchart TD
    user(["You<br/>orchestra 'task'  (one turn)<br/>orchestra chat  /  chat --resume ID"])

    subgraph iface["Interface: interfaces/cli.py (all terminal input/output)"]
        direction LR
        cli["main(): run / chat commands<br/>terminal_approver: the y/N prompt"]
    end

    subgraph control["Control plane: orchestrator.py (no terminal I/O)"]
        direction LR
        run["new_conversation() / resume_conversation()<br/>then Conversation.turn() per turn"]
    end

    cli -->|"approver + options"| run

    subgraph inputs["Config files"]
        direction LR
        agentmd["agents/base.md<br/>model, temperature, max_steps,<br/>tools, system prompt"]
        env[".env<br/>OMLX_API_KEY"]
        envyaml["environments/python-dev.yaml<br/>setup commands, env vars, prompt"]
    end

    subgraph built["Built fresh for each run"]
        direction LR
        cfg["config dict"]
        policy["Policy<br/>uses the approver the<br/>interface handed in"]
        toolset["Toolset<br/>only the tools this agent lists"]
        session["Session<br/>owns the conversation;<br/>system prompt pinned at creation"]
        tracer["Tracer<br/>appends the turn to<br/>the session's trace.jsonl"]
        policy --> toolset
    end

    agentloop["Agent loop<br/>agent.py: run_agent()"]
    omlx[("oMLX server<br/>Qwen3.8-27B")]
    ws[("the session's workspace<br/>~/.orchestra/&lt;app&gt;/sessions/&lt;id&gt;/workspace/ by default,<br/>or --workspace / workspace: in the agent file")]
    sessions[("~/.orchestra/&lt;app&gt;/sessions/&lt;id&gt;/<br/>session.json, messages.jsonl,<br/>trace.jsonl")]

    user --> cli
    run -->|reads| inputs
    inputs -->|"check everything first, then build"| built
    envyaml -.->|"provision: setup runs once,<br/>before turn 1"| ws
    built -->|handed to| agentloop
    agentloop -->|"each model call"| chatfn["calls.chat()<br/>makes the call + records it"]
    chatfn <-->|"POST /v1/chat/completions"| omlx
    chatfn -->|"one record per call"| applog[("~/.orchestra/&lt;app&gt;/log/&lt;day&gt;.jsonl")]
    agentloop <-->|"every tool call"| toolset
    toolset <--> ws
    agentloop -->|"every message: append"| session
    agentloop -->|"every step: events"| tracer
    session --> sessions
    tracer --> sessions
    tracer -.->|"each event, as it happens<br/>(listener: show_step)"| cli
```

---

## 2. One turn, step by step

`orchestra "task"` is a new session with one turn. `orchestra chat` loops: read a line, run a
turn, print the answer, repeat; every turn adds to the same session. `chat --resume ID`
reloads a saved session (repairing an interrupted history) and keeps going. The diagram
shows one turn of a new session; a resumed or later turn skips the creation steps.

The model is stateless: every turn sends the **whole** conversation. The loop ends
when the model replies without asking for a tool, or when `max_steps` runs out.

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant C as interfaces/cli.py
    participant O as Orchestrator
    participant A as Agent loop
    participant M as Model (oMLX)
    participant T as Toolset
    participant P as Policy
    participant F as Tool function
    participant R as Tracer
    participant S as Session

    You->>C: orchestra "write primes.py and run it"
    C->>O: new_conversation(agent, approver=terminal_approver)
    O->>O: check config, workspace, environment, tool names<br/>(any problem fails here, before anything is created)
    O->>S: Session.create: new folder,<br/>system prompt (+ environment prompt) = message 0
    O->>O: provision: run the environment's setup in the workspace<br/>(fails: the session is removed)
    O->>R: Tracer(session.trace_path, turn=next turn)<br/>appends to the session's trace.jsonl
    O->>A: run_agent(task, session, config, toolset, tracer)
    A->>R: start: turn_start (turn, task, agent_version,<br/>max_steps, approver, sandbox)
    A->>S: append {user: task}

    loop each step, up to max_steps
        A->>M: chat(app, model, messages + tool schemas, session)
        M-->>A: Reply (chat() has recorded the whole call<br/>in the app log, APP/log/DAY.jsonl)
        A->>R: model_call (step, record id)
        A->>S: append reply.message<br/>(reasoning left out, it is in the record)
        alt no tool_calls
            A->>R: finish: turn_end (outcome: answered)
            A-->>O: final text answer
            O-->>C: TurnResult(answer, summary: outcome + totals)
            C-->>You: answer on stdout, summary line on stderr
        else has tool_calls
            loop each tool call, in order
                A->>T: execute(name, arguments JSON)
                T->>P: check(tool, parsed args)
                alt permission is allow
                    P-->>T: None (go)
                else permission is ask
                    P->>You: approver: cli.py's y/N prompt<br/>(or deny_all: no prompt)
                    P-->>T: None, or a refusal message
                end
                opt approved
                    T->>F: fn(**arguments)
                    F-->>T: result text
                end
                T-->>A: result or error, always a string
                A->>A: write a tool record (approval, result, seconds,<br/>parent = the model call that asked)
                A->>R: tool_run (step, record id)
                R-->>C: listener show_step: prints [step N] tool(args) -> result
                A->>S: append {role: tool, tool_call_id, content}
            end
        end
    end
    Note over A,R: max_steps reached: finish, turn_end (outcome: max_steps)<br/>crash or Ctrl-C: the orchestrator's `with Tracer` writes<br/>turn_end (crashed / interrupted), then the exception continues
```

---

## 3. Inside `Toolset.execute`: the one checkpoint

Every tool call goes through these checks in order. **Nothing here raises:** each
failure becomes text the model reads next turn, so it can fix its own mistake.
Malformed calls are rejected *before* a human is ever asked.

It returns a `ToolRun`: the result, and **who decided** (`approval`, shown on the arrows
below), which the tool's record keeps. A call rejected before the policy (unknown tool,
bad JSON) has `approval: null`: nobody was asked.

```mermaid
flowchart TD
    start(["execute(name, arguments_json)"]) --> known{"name in this<br/>agent's toolset?"}
    known -->|no| e1["Error: unknown tool<br/>+ list of available tools"]
    known -->|yes| parse{"arguments are<br/>valid JSON?"}
    parse -->|no| e2["Error: not valid JSON<br/>+ example of valid JSON"]
    parse -->|yes| obj{"a JSON object?"}
    obj -->|no| e3["Error: must be a JSON object"]
    obj -->|yes| perm{"tool.permission"}
    perm -->|"allow: auto-allow"| runfn
    perm -->|ask| approver{"approver"}
    approver -->|"terminal: you typed y<br/>human-allow"| runfn
    approver -->|"terminal: anything else<br/>human-deny"| r1["The user declined this call.<br/>Try a different approach."]
    approver -->|"deny_all (--unattended)<br/>or no terminal: auto-deny"| r2["Unavailable in this run.<br/>Don't retry; say what you couldn't do."]
    approver -->|"approve_all (--yes,<br/>sandbox required): auto-allow"| runfn
    runfn["tool.fn(**arguments)"] --> ok{"raised?"}
    ok -->|no| result["result as a string"]
    ok -->|TypeError| e4["Error: bad arguments"]
    ok -->|other exception| e5["Error: ExceptionType: message"]

    classDef err fill:#fde2e2,stroke:#c0392b,color:#000
    classDef refuse fill:#fff3cd,stroke:#b7950b,color:#000
    classDef good fill:#d5f5e3,stroke:#1e8449,color:#000
    class e1,e2,e3,e4,e5 err
    class r1,r2 refuse
    class result good
```

---

## 4. The tools

| Tool | Permission | What it does | Guardrails |
|---|---|---|---|
| `read_file` | allow | Return a file's text | Paths can't leave the workspace; binary/empty files say so; long output truncated (head + tail) |
| `write_file` | allow | Create or overwrite a file | Same path rule; creates parent folders |
| `bash` | **ask** | Run a shell command in the workspace | Approval first; **runs in the macOS sandbox** (section 6); **allowlisted environment only** (no API keys, not the harness's own Python); stdin closed; timeout kills the whole process group; output truncated; exit code always reported |

Every tool function takes a `ToolContext` first (today: just the workspace path). `Toolset`
passes it on every call; it isn't in any schema, so the model can neither see nor set it.

**Which workspace:** `--workspace PATH` wins, then `workspace:` in the agent file (relative to
the project root), else a fresh empty folder inside the session. A given folder must already
exist. The session records its workspace when created, so resuming works on the same files.

Tools come from the built-ins plus the project's own: its `tools.py` (defining `TOOLS`, loaded
by `Project.find`/`Project.at`, so the CLI picks them up) and any passed from Python. A project
adds tools without editing the harness. An agent only gets the tools its `.md` file lists. A tool it wasn't given can't run,
even if the model invents a call to it.

---

## 5. Environments: how a workspace is set up

An environment is a config file the **harness** applies before the agent starts, so setup is
deterministic and costs the agent no steps. Setup commands run without approval: they come
from a file you wrote (trusted), not from the model (untrusted).

```yaml
# environments/python-dev.yaml          (agents/base.md has: environment: python-dev)
description: Python 3.12 virtualenv with pytest
setup:                                  # run in the workspace, in order; any failure stops
  - uv venv --quiet --python 3.12 .venv
  - uv pip install --quiet --python .venv pytest
env:                                    # added to the agent's commands; PATH is prepended
  PATH: "{workspace}/.venv/bin"
  VIRTUAL_ENV: "{workspace}/.venv"
prompt: |                               # appended to the system prompt automatically
  Your workspace has a Python 3.12 virtualenv in .venv with pytest installed. ...
```

- **Which one:** `--environment NAME` (or `none`) wins over `environment:` in the agent file.
- **It belongs to the workspace:** provisioning writes `<workspace>/.orchestra/environment.json`
  (name + version) last, after every command succeeded. Same version already there: skipped
  (a shared workspace is set up once). A different version: refused, never set up over the top.
- **Same environment for commands and setup:** both run with `ToolContext.command_env()`, the
  allowlisted variables plus the environment's, so neither sees the harness's secrets.
- **Provenance:** the resolved config includes `environment: {name, version}`, where the version
  hashes the spec *and* its template files, so changing an environment changes `agent_version`
  (which each turn's `turn_start` records).

---

## 6. The sandbox: what bash commands can touch

`bash` asks `ctx.sandbox` to `prepare()` each command. On macOS the default is **Seatbelt**:
the command runs under `sandbox-exec` with rules generated for its workspace, and the
operating system enforces them. (`--no-sandbox` runs commands unconfined.)

| | Allowed | Blocked |
|---|---|---|
| **Write** | the workspace, `/dev` | everywhere else (`/tmp`, your home folder, the harness) |
| **Read contents** | everything outside your home folder; in home only the workspace and the environment's `sandbox.readable` (python-dev: uv's Pythons) | the rest of home: `~/.zshrc`, `~/.ssh`, the harness `.env`, other sessions, folder listings |
| **Check existence** | everywhere (tools like pytest and git walk up the tree looking for config files) | |
| **Network** | local sockets; the internet if the environment sets `sandbox.network: true` | the internet, by default |

**Who decides what:** the interface decides *whether* there's a sandbox (Seatbelt, or none with
`--no-sandbox`); the session's environment decides *what its commands need* (the `sandbox:`
section of its file, recorded in `session.json` when the session is created). `build_toolset`
combines them: `sandbox.with_rules(session.sandbox_rules)`.

Temp files go to `<workspace>/.tmp` (`TMPDIR`). Each turn's `turn_start` records `sandbox`.

**`--yes` (`approve_all`) is only allowed with the sandbox on**: with nobody approving, the
sandbox is the safety net. `require_sandbox_for_auto_approval()` in `policy.py` is the one
place that rule lives; the CLI calls it for a clear error, and the orchestrator calls it
again before creating anything, so code that skips the CLI can't bypass it.
`read_file`/`write_file` don't use the sandbox (they run inside the harness); `_resolve()`'s
path check confines them instead.

**Why sessions live in `~/.orchestra/<app>/sessions/`, outside this project:** tools walk *up*
from their folder looking for config. A workspace inside the harness project made git treat it
as part of the harness repository, and pytest read the harness's `pyproject.toml`. Outside, each
workspace is a clean folder. (Sessions from before apps are in `~/.orchestra/sessions/`;
`~/projects/orchestra-sessions` is a symlink to that old folder.)

---

## 7. Chat: many turns, one session

```text
$ orchestra chat                        $ orchestra chat --resume 2026-10-20T18-55-51_base_66ec
you> Create fruits.txt ...            you> which one did you add last time?
you> Add a fourth fruit to it ...     -> "mango", remembered from the earlier process
```

- **What's fixed when the session is created:** system prompt, workspace, environment.
  Resuming can't change them (`--agent`/`--workspace`/`--environment` with `--resume` is an error).
- **What comes from the agent file each time:** model, temperature, max_steps, tools; each
  turn's trace records exactly what it used.
- **Ctrl-C during a turn** stops only that turn: `session.repair()` answers any tool call left
  without a result (the API would reject the next request otherwise), and the prompt comes back.
  **An error** (e.g. the model server going away) does the same. Ctrl-C/Ctrl-D/`/exit` at the
  prompt leaves, printing the command to resume.

---

## 8. What the model sees: the conversation grows

From a real run of `"Write primes.py that prints the first 10 primes, run it"`:

```text
request 1: [system] [user]
request 2: [system] [user] [assistant: write_file] [tool: Wrote 381 characters]
request 3: [system] [user] [assistant: write_file] [tool: ...] [assistant: bash] [tool: [2, 3, 5, ... 29] (exit code 0)]
answer:    "Done! I created primes.py and ran it. The output was ..."
```

History is append-only: each request starts with the previous one, unchanged. That's
what lets oMLX reuse its prompt cache instead of re-reading the whole conversation.

The history lives in the **session**, which owns it: `session.messages` is read-only, and
`session.append()` is the only way to add to it, saving each message to `messages.jsonl`
as it happens. A second turn in the same session starts from all of the first:

```text
turn 2, request 1: [system] [user: turn 1 task] ... [assistant: turn 1 answer] [user: turn 2 task]
```

**Session vs. trace vs. records:** the session is the *current state* (exactly what the model
sees next, until it grows long: then compaction sends a shorter form, section 18); the trace is the *ground truth of the session's
history* (what happened, in order, never rewritten); records hold the *content* of each model
call and tool run (section 10). Why: [docs/decisions.md](docs/decisions.md).

```text
~/.orchestra/orchestra-cli/sessions/2026-10-20T14-13-59_base_8569/
  session.json      id, app, agent, agent_version, workspace, created: written once, never changed
  messages.jsonl    the conversation, one message per line
  trace.jsonl       the session's history; its turn_start lines are the only record of which turns happened
  workspace/        where the agent works (unless the session was given another folder)
```

---

## 9. What a trace records

**The trace is also how interfaces see progress.** The agent loop never prints: it reports
each event to the tracer, which writes it to the file and then calls any *listeners* with it.
`Conversation.turn(task, on_event=...)` is how an interface attaches one; the terminal's
`show_step` prints each `tool_run` as it finishes (listeners also get the tool's name,
arguments, and result live, which the trace file doesn't store). A web UI would attach a listener that
streams events to the browser, with no change to the agent loop.

One JSONL file per session, appended to by each turn: `~/.orchestra/<app>/sessions/<id>/trace.jsonl`.
The format is defined in one place, `tracer.py`: the agent reports what happened
(`start`, `model_call`, `tool_run`, `finish`), and the tracer decides what's recorded.
**The trace holds references and facts no record has, never copies:** model calls and tool
runs are records (section 10), and the trace's `model_call` / `tool_run` events hold only
their record ids, in order. Anything derivable isn't stored: token totals are sums over the
records, a turn's time is `turn_end`'s time minus `turn_start`'s, its answer is the last
model call's response. Why this split, and what was rejected: [docs/decisions.md](docs/decisions.md).
One tracer = one turn. The orchestrator owns it with `with Tracer(path) as tracer:`,
so even a crash or Ctrl-C ends the turn with exactly one `turn_end`.
Each line is flushed as it happens, so a crashed turn still leaves its trace.
From a real run:

```text
turn_start  turn=1  task="Use bash to run: echo approved-run..."  agent_version=0915a4a3ac62
            max_steps=20  approver=terminal_approver  sandbox=seatbelt
model_call  step 1  record=chat_2026-10-24T17-07-23_e5985c   (asks for bash)
tool_run    step 1  record=tool_2026-10-24T17-07-26_05b42f   (human-allow, "approved-run (exit code 0)")
model_call  step 2  record=chat_2026-10-24T17-07-26_65f572   (the final answer)
turn_end    turn=1  outcome=answered
```

| Event | When | Fields |
|---|---|---|
| `turn_start` | once per turn, first | turn, task, `agent_version`, max_steps, approver, sandbox |
| `model_call` | every model call | step, **record**: the chat record has the request, response, reasoning, usage |
| `tool_run` | every tool call | step, **record**: the tool record has approval, result, seconds; its `parent` (the model call) has the name and raw arguments |
| `turn_end` | once per turn, last | turn, outcome: `answered` / `max_steps` / `crashed` / `interrupted` (+ error if crashed) |

Listeners get two things the file doesn't store: a `tool_run`'s name, arguments, and result
(the terminal prints them), and `turn_end`'s totals (steps, tool calls, tokens, seconds: the
terminal's summary line). `TurnResult.summary` has the same totals.

**Provenance**: what produced a turn, so turns can be filtered later (evals, fine-tuning data).
A hash *identifies* content; it doesn't store it.

| Field | Where | Meaning | Recoverable? |
|---|---|---|---|
| `agent_version` | `turn_start` | 12-char hash of the agent definition (name excluded): same content, same version | Yes: its parts are in the records (model, temperature, system prompt, tools), `turn_start` (max_steps), and `session.json` |
| `orchestra.version` / `.installed` | every record | the package's version; how it got there: `checkout` (its own source), `git` (a git install), or `path` (a folder or wheel) | |
| `orchestra.commit` / `.dirty` | every record | the commit: from git in a checkout (with `dirty`), from the installer's record for a git install (never dirty), `null` for a path install | Via `git checkout`, only if `dirty` is false |
| `request.model` / `response.model` | every chat record | the model asked for, and the one the server says answered | Only if the same weights still exist |

---

## 10. Recorded model calls: `chat()` and records

Any app can call a model through orchestra, and every call is recorded in the same
function that makes it, so none can go unrecorded. Orchestra acts as a service: the
app says who it is (`app`) and can attach its own data (`metadata`); orchestra keeps
both with the record and never reads them.

```mermaid
flowchart LR
    app(["an app<br/>chat(app=, model=, messages=, metadata=)"]) --> start["records.start<br/>check app + metadata<br/>(fails before any model time)"]
    start --> send["providers.send()<br/>picks oMLX or Claude by the model's name,<br/>returns plain dicts"]
    send -->|reply| ok["record: request (images inside it<br/>replaced by a line), response<br/>(reasoning too), usage"]
    send -->|error, Ctrl-C| bad["record: request + error"]
    ok --> save["records.save<br/>&lt;app&gt;/log/&lt;day&gt;.jsonl"]
    bad --> save
    save -->|Reply| app
    bad -.->|then raised| app
```

- **One record = one model call,** holding the full request (what was sent, except images: below), so each
  record is a complete example on its own: for tracking now, for training later.
- **Images aren't kept** (R30): an image sent inside the messages (an `image_url` part with a `data:`
  URL) goes to the model as given, and the record gets `[image/jpeg, 48 KB, not kept]` in its place
  (`records.without_images`). `chat(..., keep_images=True)` records it whole. The UI uses the same
  function to show older records that did keep images, so a page never dumps megabytes of data.
- **`records.py` owns the format** and is the only code that writes it. Every record has
  the same envelope (`v`, `id`, `parent`, `session`, `symphony`, `app`, `kind`, `time`, `seconds`,
  `error`, `metadata`, `orchestra`). Format version 2 added `symphony`. `kind: "chat"` adds `request`, `response`, `usage`;
  `kind: "tool"` (written by the agent loop) adds `tool_call_id`, `approval` (auto-allow /
  auto-deny / human-allow / human-deny, or null if never asked), and `result`, with the
  model call that asked for it as its `parent`.
- **Grouped by app, then day:** `~/.orchestra/jewels/log/2026-10-24.jsonl`. Each app's folder
  also holds its sessions (`~/.orchestra/jewels/sessions/`); `records.app_dir` is the one place
  that says where an app's folder is.
  Orchestra's own callers are named `orchestra-<name>` (the CLI will be `orchestra-cli`).
- **The agent loop uses it too:** each step is `chat(app=session.app, session=session.id, ...)`,
  so an agent's calls land in its app's log like any other, and the trace only points at them.
  A session records its `app` in `session.json`, so a resumed session keeps it.
- **Ephemeral calls record nothing:** `chat(..., ephemeral=True)` still checks the app and
  metadata and makes the call, but skips `records.save`, so there's no record and `reply.id`
  is `None`. Opt-in per call; the default is always to record.
- **Reading them back:** `orchestra log` (totals per app, an app's latest records, one record
  by id). The reading is in `records.py` too (`apps`, `read`, `find`, `summarize`), so it stays
  the one module that knows a record's fields; the CLI only prints.
- **Two providers, one record:** a model named `claude:<model>` is answered by Claude instead of the
  local server (section 15); the record is the same either way.
- **How other apps use it:** [docs/for-apps.md](docs/for-apps.md).

---

## 11. How the code is organized

```text
src/orchestra/
  interfaces/   cli.py          where a human talks to the harness, in the terminal
                gateway.py      where another app talks to it: chat() over HTTP (orchestra gateway)
                ui.py, pages.py a web page that shows what orchestra holds (orchestra ui): ui.py speaks HTTP, pages.py is the HTML
                wording.py      how counts, tokens and durations are written, for the CLI and the UI
  orchestrator.py               wiring: Conversation, new/resume, no terminal I/O
  symphony.py                   a symphony's folder: symphony.json, content/, CONDUCTOR.md
  agent.py                      the loop
  calls.py                      chat(): one model call for any app, made and recorded
  records.py                    the record format: writes <app>/log/, reads it back (apps, read, find, summarize), app_dir()
  providers/    __init__.py     send() and check(): pick the provider from the model's name
                omlx.py         the model server: client (cached; 600 s timeout, 2 retries), send (the only code that has a client or knows oMLX's responses)
                claude_cli.py   Claude through the `claude` command: the locked-down command line, running it, reading what it prints
                tool_server.py  how the `claude` command reaches the caller's tools: a small local server, alive for one call
  tools/        base.py, toolset.py, builtin/{fs,shell}.py
  policy.py  config.py  environment.py  session.py  tracer.py  provenance.py  sandbox.py
```

Arrows mean "imports". They only point one way: nothing imports an interface (except the CLI,
which starts the gateway and the UI),
nothing but the interface imports the orchestrator,
tools never import the machinery around them, and `policy.py` imports nothing at runtime.

```mermaid
flowchart TD
    climod["interfaces/cli.py<br/>terminal interface:<br/>commands, chat loop, y/N prompt"] --> orch
    climod --> gatewaymod["interfaces/gateway.py<br/>chat() over HTTP"]
    climod -->|orchestra log| records
    climod --> uimod["interfaces/ui.py<br/>the web page: HTTP"]
    uimod --> pagesmod["interfaces/pages.py<br/>the pages' HTML"]
    uimod --> records
    uimod --> sessionmod
    uimod --> symphonymod
    uimod --> tracer
    uimod --> orch
    pagesmod --> wording["interfaces/wording.py<br/>1.2M, 11h 32m"]
    climod --> wording
    gatewaymod --> calls
    gatewaymod --> providers
    gatewaymod --> records
    orch["orchestrator.py<br/>control plane: Conversation,<br/>no terminal I/O"] --> agent["agent.py<br/>the loop"]
    orch --> loader["config.py<br/>Project (root + its tools); reads + resolves<br/>agents/ and environments/ into a RunConfig"]
    orch --> providers["providers/<br/>send and check pick one: omlx.py (client, send,<br/>accepts_key, error_response)<br/>or claude_cli.py (the claude command)"]
    base --> sandboxmod["sandbox.py<br/>Seatbelt: confine bash"]
    agent --> calls
    loader --> envmod
    loader --> tools_api
    orch --> sessionmod["session.py<br/>conversation on disk"]
    orch --> symphonymod
    orch --> envmod["environment.py<br/>load + provision"]
    envmod --> base
    agent --> sessionmod
    sessionmod --> envmod
    orch --> policy["policy.py<br/>Policy, approvers"]
    orch --> tools_api["tools/__init__.py<br/>public API"]
    orch --> tracer["tracer.py<br/>JSONL events"]
    agent --> tracer
    symphonymod["symphony.py<br/>a symphony's folder:<br/>symphony.json, content/"] --> records
    calls["calls.py<br/>chat(), Reply"] --> records["records.py<br/>record format (write + read),<br/>app folders"]
    calls --> providers
    records --> prov
    tracer --> prov["provenance.py<br/>agent hash, git state"]
    agent --> tools_api
    tools_api --> toolset["tools/toolset.py<br/>REGISTRY + Toolset"]
    toolset --> policy
    toolset --> builtin["tools/builtin/<br/>fs.py, shell.py"]
    toolset --> base["tools/base.py<br/>Tool, ToolContext, agent_env, truncate"]
    builtin --> base
    base -.->|"Permission type only"| policy
```

---

## 12. The gateway: `chat()` over HTTP, for any app

Any app, in any language, can have its calls recorded by changing one setting: its base URL.
The gateway is a second interface, beside the CLI. It does nothing itself: `chat()` makes
and records the call, and the provider (the only code that knows the server) checks the key
and turns a failure into an HTTP error.

```mermaid
sequenceDiagram
    autonumber
    participant App as an app (textbot, curl, any OpenAI client)
    participant G as interfaces/gateway.py
    participant P as providers/omlx.py
    participant C as calls.chat()
    participant R as records
    participant M as oMLX :8000

    App->>G: POST /textbot/v1/chat/completions<br/>Authorization: Bearer key, OpenAI JSON body
    G->>P: accepts_key(key)?
    alt not the model server's key
        G-->>App: 401, nothing recorded
    end
    G->>G: app from the path, check the body<br/>(unsupported option or stream: 400, nothing recorded)
    G->>C: chat(app="textbot", model, messages, options, metadata)
    C->>M: the request, exactly as sent
    M-->>C: response
    C->>R: record: request, response (reasoning too), usage, metadata
    C-->>G: Reply (raw = the server's response, unchanged)
    G-->>App: 200, the server's JSON + X-Orchestra-Record header
    Note over C,G: a failed call is recorded with its error, then passed on:<br/>the server's own status (a 200 with only an error: 500),<br/>502 unreachable, 504 timeout
```

- **Port 8001** (`$PORT`), on `127.0.0.1` only.
- **`GET /health`** is for monitor-hub and needs no key. It answers `ok`, or `issues: the last call failed
  with a 502` when the gateway is up but its last call failed (any 5xx), until a call works again. A
  request the gateway refused (4xx) is the caller's mistake and changes nothing, and an ephemeral call
  leaves no trace here either.
- **`GET /api/tile`** is for monitor-hub's orchestra tile and needs no key either. It answers today's
  numbers as JSON (`records.day_summary`): model calls, how many failed or were cut off, tokens, model
  time, the apps that called and when, and when the newest record of all was. Counts, app names and
  times only: nothing a call sent or got back. The hub draws its tile from this shape, so changing it
  means changing the hub.
- **Always on** through launchd (`launchd/install.sh`): started at login, restarted if it stops. Its log
  has a line per request, except these two (the hub asks each every minute) and ephemeral calls.
- **`GET /<app>/v1/models`** passes on the server's model list (not a model call: not recorded), because
  clients like chaos check it before they start.
- **Faithful or refused:** the gateway sends exactly what it was asked, or refuses (400) and
  says why. It never drops an option it can't handle, because the record must be what was sent.
- **The same record as `chat()`:** the app is the first part of the path; `metadata` in the
  body is kept with the record and never sent to the model.
- **Ephemeral:** `/<app>/ephemeral/v1/chat/completions` is `chat(..., ephemeral=True)`: no record,
  no `X-Orchestra-Record` header, and no line in the gateway's own request log.

---

## 13. Symphonies: a long-lived folder sessions share

A symphony is general: any app can have them, and orchestra doesn't know what one is for
(a contact, a project, a night of building). It holds three things: its sessions, its own
content, and links to things outside orchestra (requirements.md, R8 and R18-R28).

```text
~/.orchestra/<app>/symphonies/<name>/
  symphony.json      name, app, agents (any number; each session runs one), links, created
  content/           the symphony's own files: deleted with it
    CONDUCTOR.md     the guide to how it works and what it holds: written by the app,
                     kept current by agents, loaded into every session
    static/          files agents can read but never change (only the app writes them)
  sessions/<id>/     its sessions, each running one of its agents; resumed by id like any session
  .lock              held while one of its sessions runs a turn: the next one waits
                     (an ephemeral session is never here: it lives in a temporary folder outside orchestra)
```

- `Symphony.create(name, app=, agents=[...], conductor=)` makes one; `Symphony.open(name, app=)` reopens it;
  `add_agent(name)` lets its sessions run one more. Agents are named, not defined, here: a later
  agent builder (R26) can supply their definitions without symphonies changing.
- The app reads and writes `content/` directly, like any folder; agents change it with their file tools.
- A session in a symphony: `symphony = Symphony.open("project-x", app="myapp")`, then
  `new_conversation("builder", app="myapp", symphony=symphony)`. The agent must be one the symphony
  lists; the session is kept in the symphony's `sessions/`, and every model call and tool run it makes
  is recorded with `symphony: "project-x"`. Two sessions can run different agents.
- **What a session starts with:** its agent's prompt, then the symphony's overview (`Symphony.overview()`):
  `CONDUCTOR.md` in full, its other files listed (not opened), and its past sessions with each one's
  agent and start time. Fixed when the session starts, like the prompt, so a change reaches the next
  session. Long lists are cut to the first 100 files and the latest 20 sessions.
- **Ephemeral sessions** (`new_conversation(..., ephemeral=True)`, R5 and R25) keep nothing and record
  nothing: a temporary folder outside `~/.orchestra`, removed by `conv.end()` (or when dropped, or at
  exit). In a symphony every folder and link is read-only to them except their own scratch, and
  they're told so. They still take their turn like any session.
- **Links** point to things outside orchestra: `add_link(name, kind, target, writable=False)`. A kind
  (`links.py`) says what a target is and how it's read: `folder` and `file` to start. The overview
  lists them. An agent opens any link with the `open_link` tool (read by its kind), and a folder link is
  also a named folder for the file tools and bash (`jewels/src/app.py`, `$JEWELS`): writable only if
  the link says so. A coding project is a symphony with a writable folder link. An app adds its own
  kinds the way it adds tools: `LINK_KINDS` in its `tools.py` (e.g. a message thread read from the
  app's own database), so orchestra never needs to know what's behind a link.
- **What its file tools see:** named folders, and every path starts with one's name
  (`symphony.FOLDERS`, the one definition):

  | Folder | Is | Agent can |
  |---|---|---|
  | `content/` | the symphony's files | read and change |
  | `static/` | `content/static/` | read only (a write is refused even as `content/static/...`) |
  | `sessions/` | past sessions | read only |
  | `scratch/` | this session's own folder | read and change; not part of the symphony, deleted by `conv.end()` |

  Bash takes the same paths: it runs in the session's `folders/`, which holds a shortcut (symlink) to
  each folder by name, so `cat content/plan.md` works (the bash tool makes them; `conv.end()` removes
  them). After a `cd`, each folder's full path is also in a variable: `$CONTENT`, `$SCRATCH`, ... Its
  sandbox follows the same rule as the file tools: the most specific folder holding a path decides,
  so `$CONTENT/static/...` is still read-only, and the session's own scratch (inside `sessions/`) is
  still writable. The rest of your home folder stays unreadable, as for any session.

---

## 14. The UI: what orchestra holds, in a browser

`orchestra ui` serves a web page on this Mac (port 8002). It only shows: every request is a
GET, and nothing it does starts a session, calls a model or changes a file. Each page is built
when it's opened, from the files as they are then.

```mermaid
sequenceDiagram
    autonumber
    participant B as your browser
    participant U as interfaces/ui.py
    participant R as records.py
    participant P as interfaces/pages.py
    B->>U: GET /jewels
    U->>U: is the request addressed to 127.0.0.1 or localhost? (else 403)
    U->>R: apps(), read("jewels"), summarize(...)
    R-->>U: jewels' records and totals
    U->>P: calls(app, totals, rows)
    P-->>U: one whole page of HTML (every text escaped)
    U-->>B: 200, with "no scripts, nothing from outside" and "don't keep this" headers
```

| Address | Shows |
|---|---|
| `/` | every app with its totals (what `orchestra log` prints) |
| `/<app>` | the app's totals, then its latest 200 calls, newest first (`?all`: every one) |
| `/<app>/calls/<id>` | one record opened: a model call's request and reply (the system prompt and the thinking folded shut), or a tool run's call and result; then the record as stored |
| `/<app>/sessions` | the app's sessions, newest first: agent, what was first asked, turns, and a mark if the last turn didn't end with an answer |
| `/<app>/sessions/<id>` | one session turn by turn, from its trace (`tracer.read_turns`): what was asked, then each model call and tool run in order, read from its record and linked to it |
| `/<app>/symphonies` | the app's symphonies: agents, how many sessions and links |
| `/<app>/symphonies/<name>` | one symphony: `CONDUCTOR.md` in full, its content files, its links, its sessions |
| `/<app>/symphonies/<name>/content/<path>` | one content file, as text (only files inside `content/`: `Symphony.content_file` refuses anything else) |
| `/<app>/symphonies/<name>/sessions/<id>` | one of its sessions, turn by turn |
| `/health` | `ok` |

- **Who knows what:** `ui.py` speaks HTTP and decides which data a page needs; the data's owner
  reads it (`records.py`, `session.list_sessions`, `tracer.read_turns`, `symphony.py`); `pages.py` turns it into HTML and reads nothing.
- **Nothing in a page can run.** Text from a record goes through `html.escape`; there's no
  JavaScript at all; and the page is sent with a rule that tells the browser to run no script and
  load nothing from elsewhere, in case some text got through anyway.
- **A damaged log line** is shown as an error naming the file and line, not skipped.

---

## 15. Claude, through the `claude` command

A call whose model is named `claude:<model>` is answered by Claude instead of the local model.
Orchestra doesn't talk to Anthropic itself: it runs the `claude` command (Claude Code) that's
installed and signed in on this Mac, once per call, and reads what it prints.

```mermaid
sequenceDiagram
    autonumber
    participant App as an app
    participant Chat as chat()
    participant Send as providers.send()
    participant Cli as claude_cli.py
    participant Cmd as the claude command<br/>(a separate program)
    participant Anthropic

    App->>Chat: model="claude:sonnet", messages
    Chat->>Send: the request
    Send->>Cli: the model starts with "claude:"
    Note over Cli: refuse what the command can't take:<br/>tools, temperature, max_tokens, images.<br/>Write earlier turns into the prompt
    Cli->>Cmd: run it in a new empty folder<br/>system messages: --system-prompt<br/>the prompt: standard input
    Note over Cmd: starts with two tools only:<br/>WebSearch, WebFetch.<br/>No bash, no file tools, no connectors,<br/>none of this Mac's Claude Code setup
    Cmd->>Anthropic: the prompt (this leaves the Mac)
    Anthropic-->>Cmd: the answer (after any searches, run by Claude Code itself)
    Cmd-->>Cli: one JSON object per line:<br/>what it started with, each step, the result
    Note over Cli: check what it started with.<br/>Anything beyond the two tools:<br/>fail, and throw the answer away
    Cli-->>Chat: the same plain dict as oMLX's,<br/>plus what Claude ran on the way (ran)
    Note over Chat: recorded like any call,<br/>with response.ran
    Chat-->>App: Reply
```

- **Named, never assumed.** Only a model starting with `claude:` goes to Claude; everything else is the
  local server. Nothing in orchestra picks Claude by itself, because the prompt leaves this Mac and the
  call counts against the Claude plan.
- **Claude can change nothing.** The lock-down is the command line built in `claude_cli.command()`: the
  two web tools are the only tools that exist, anything that would ask for permission is refused, and
  none of this Mac's Claude Code settings, skills, hooks or connectors are loaded. The check afterwards
  reads the tools the command reports it started with.
- **Claude runs its own tools.** With the local model, the model asks for a tool and orchestra runs it
  (section 2). Here a search happens inside the one call, and so does any tool of the caller's that
  Claude uses (section 16).
- **What Claude looked up is kept.** Each search and each page it opened, with what it was given and what
  it got back, is on the reply (`reply.ran`) and in the record (`response.ran`), in order. The UI's call
  page shows them before the answer. They're part of the one `chat` record, not `tool` records: those are
  for tools orchestra ran. A local call's record has no `ran`.
- **The sign-in is the command's own** (`claude auth login`, done once in a terminal). Orchestra holds no
  key for Claude. The command is started without the variables Claude Code sets for its own sessions,
  and without `ANTHROPIC_API_KEY`, so a call is never billed to a key by surprise.
- **A conversation is written out.** The command takes one prompt, not a list of messages. One user
  message is passed on as it is. With earlier turns, each is written into the prompt inside a tag saying
  who spoke (`<turn from="user">`), followed by the newest message. A tool call and its result in the
  conversation become one `<used_tool>` tag. The record keeps the messages as the app sent them. Claude
  reads its earlier answers as text it's shown; to show it what it looked up too, append `reply.messages`
  to the conversation instead of `reply.message` (section 16).
- **A session can run on it.** An agent file with `model: claude:<model>` and `temperature: null` works,
  and its session is saved and resumable. Starting it checks that the `claude` command is installed
  (`providers.check`), where a local agent's start checks the local server's key. How its tools reach
  Claude is section 16.
- **Through the gateway too.** The gateway calls `chat()`, so a `claude:<model>` request over HTTP works
  the same and is answered in the shape an OpenAI client expects. Its model list is the local server's,
  then Claude's when the command is installed. A request Claude can't take is a 400; the command failing
  is a 502. The gateway asks for the local server's key whichever model is wanted.
- **Not built:** images.

---

## 16. Claude with the caller's tools

The local model asks for a tool and waits; orchestra runs it and sends the result in the next call
(section 2). The `claude` command can't do that: it runs its own loop and only gives back a final
answer. But it can load tools from a small server and call them itself. So for one call, orchestra
is that server.

```mermaid
sequenceDiagram
    autonumber
    participant Caller as the caller<br/>(chat with tools= and run_tool=)
    participant Cli as claude_cli.py
    participant Server as ToolServer<br/>(tool_server.py)
    participant Cmd as the claude command
    participant Anthropic

    Caller->>Cli: the request, its tools, and a function that runs one
    Cli->>Server: start: 127.0.0.1, a free port, a new secret
    Cli->>Cmd: run it, pointed at the server<br/>(address and secret in a file only this user can read)
    Cmd->>Server: which tools do you have?
    Server-->>Cmd: the request's tools
    Cmd->>Anthropic: the prompt, and those tools
    loop each tool Claude wants
        Anthropic-->>Cmd: call read_file("content/plan.md")
        Cmd->>Server: tools/call
        Server->>Caller: run_tool(the call)
        Note over Caller: the caller decides what the tool may do,<br/>runs it, and records it
        Caller-->>Server: the result, as text
        Server-->>Cmd: the result
        Cmd->>Anthropic: the result
    end
    Anthropic-->>Cmd: the final answer
    Cmd-->>Cli: what it started with, each step, the result
    Cli->>Server: stop
    Note over Cli: check it started with exactly<br/>the tools it was given
    Cli-->>Caller: the answer, and what ran (ran)
```

- **The tools are the caller's own.** The server offers exactly the function schemas in the request, the
  same ones a local model would be sent, and hands each call to the caller's `run_tool` in the shape a
  local model's tool call has. What a tool may do is decided where it always was.
- **Kept to itself.** The server listens on this Mac only, on a port picked at start, for one call. Every
  request must carry its secret, which reaches the command in a file only this user can read, never on
  the command line. One tool runs at a time, even if Claude asks for two at once.
- **Claude gets those tools and nothing else.** A call that's given tools doesn't get the web tools unless
  it says `web=True`. After the call, orchestra checks the command started with exactly the tools it was
  given and no other tool server, and throws the answer away otherwise.
- **`reply.ran` says who ran what:** `ran_by` is `"orchestra"` for one of the caller's tools and `"claude"`
  for one of its own (a web search).
- **Not through the gateway:** an HTTP caller's tools can't be run from here, so `tools` is still a 400 there.
- **The agent loop is such a caller.** It gives `chat()` its tools and a `run_tool` that is the same
  `_run_tool` it uses for the local model: `Toolset.execute` (the agent's tool list, the symphony's folders,
  approval, the sandbox), then a `tool` record. So an agent with tools, and a symphony session, runs on
  Claude with nothing about what a tool may do written twice. What the agent's file lists is what Claude
  can do: only reading tools, and it changes nothing. `web: true` in the file adds Claude's web tools.
- **A turn on Claude is one step.** The local model takes a model call per step (section 2). Claude Code
  runs the whole turn inside one call, so the turn has one model record, and each tool run is recorded
  and traced while that call is still going: in the trace, and on the session's page in the UI, the tool
  runs come first and the model call, with the answer, last. Each tool record's parent is that model
  call, which lists them in `ran`.
- **A symphony can mix agents:** each agent's file names its model, so one can run on Claude and another
  on the local model, reading and changing the same `content/`.
- **The next turn is shown what this one read.** `reply.messages` is what a reply adds to the conversation:
  for Claude, an assistant message asking for the tools that ran, a tool message with each result, then
  the answer, the same shape a local agent's turn leaves. The loop saves those, so a session's saved
  conversation looks alike whichever model ran it. When the next turn is written into one prompt
  (section 15), each earlier tool becomes a `<used_tool>` tag holding what it returned.
- **Writing and `bash` work the same way,** if the agent's file lists them: run once with the real model
  (a write to `content/`, a sandboxed command). That time Claude declined to touch `static/` by itself, so
  the refusal of such a write is shown by the tests, not by the real model.

---

## 17. Symphony sessions for apps that aren't Python

subroutiner runs on the Mac's own Python 3.9 and can't import orchestra, so the always-on
gateway runs its sessions (`hosting.py`). One HTTP call is one turn.

```
 the app (any language)                    the gateway (orchestra's process)                 the model
 ──────────────────────                    ─────────────────────────────────                 ─────────
 POST /<app>/symphonies ────────────────►  open_symphony: make it if it isn't there
 POST .../<name>/sessions ──────────────►  start: new_conversation(agent, project, symphony)
   {"agent", "project", "message"}           └─ turn ──► run_agent ──────────────────────►  chat()
                                                          │  the model asks for a tool  ◄────┘
                                                          ▼
 the app's own server  ◄── HTTP ────────  the app's tools.py, loaded from "project",
   (checks the call, does the work)        runs here; told context.session, context.symphony
        │ result ────────────────────────► back to the model, until it answers
 ◄──────────────────────────────────────  {"session", "answer", "outcome"}
 POST .../sessions/<id>/turns ──────────►  turn: resume the session, one more turn
 POST .../sessions/<id>/notes ──────────►  note: append a message, no model call
   {"text": "Sent Tue 8:00 AM: gym"}         (waits for the symphony's turn lock; trace gets a "note" line)
```

- `outcome`: `answered`, or `cut_off` / `max_steps` when there is no answer to use.
- An app reaches only its own sessions: the path's app and symphony must be the session's.

## 18. Compaction: what a long session is sent as

One rule for every session (`compaction.py`). The session's file never changes; only what
the model is sent does.

```
 messages.jsonl (kept whole, always)                       what the model is sent after compaction
 ───────────────────────────────────                       ───────────────────────────────────────
 0    system prompt            ─────────────────────────►  system prompt
 1    oldest                   ─────────────────────────►  oldest 3 messages
 2      3
 3    messages
 4  ┐                                                       ┌──────────────────────────────────┐
 ...│ everything between   ── one model call, recorded ──►  │ one summary, standing for 4..397 │
 397┘                                                       └──────────────────────────────────┘
 398  newest                   ─────────────────────────►  newest 3 messages
 399    3
 400  messages
 401  (added later)            ─────────────────────────►  ...and whatever comes after them
```

```
 agent loop, each step:
   chat(messages = compaction.view(session))          the whole session, or the shorter form
   append the reply (and any tool results)
   compaction.after_call(session, model, tokens used)
        used  >  half the model's window?  ── no ──►  nothing
              │ yes                                    (window: what the model server reports)
              ▼
        summarize everything between the oldest 3 and the newest 3   (old summary included)
        still over the limit?  cut by position: oldest 3, then the summary, then older of the newest
        write compaction.json; the trace gets a "compaction" event
```

- A tool call always stays with its results, so "3" can be 4 or more at an edge.
- A failed summary call changes nothing: the turn's answer is returned, the next call tries again.

## Not built yet

What's planned, in rough order. Each becomes a diagram change when it lands.

- **chaos through the gateway.** (jewels and better-pixels use `chat()`; textbot and subroutiner use the gateway's symphony sessions.)
- **The agent builder** (R26): models, skills, tools, and prompts put together into agents, versioned.
- **Symphony follow-ups:** several sessions at once.
- **The UI, always on and doing things:** it has no sign-in, so always on it would show every prompt to any account on this Mac. It stays hand-started until it has one; later, starting a session from the page.
- **More ways to read records:** a session as a tree of its records; search.
- **Reading traces:** `orchestra show <trace>` to print a past run readably, and a summary line (steps, tokens, cache hits, time) at the end of each run.
- **More tools:** `list_dir`, `edit`, eventually `web_search` and MCP servers.
- **Claude, the rest:** images; a limit on how many tools one turn may call.
