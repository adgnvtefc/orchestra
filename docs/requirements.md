# Requirements

What orchestra must do, as agreed. This is the list we build against: every change should
trace back to a requirement here, and a requirement changes only by editing this file.
Why things are the way they are: [decisions.md](decisions.md).

**Status:** ✅ done · 🟡 partly · ⬜ not yet

## Direction (2026-11-21)

Orchestra is **the platform my apps run their local models through**: every call recorded,
memory for long-running conversations (symphonies), and easy to plug into. It is not mainly a
coding agent; frontier tools do that better. Coding features stay, but are **secondary**:
they're kept working, not extended, until an app needs them.

---

## Connecting: low overhead for calls, a library for the rest

| # | Requirement | Status |
|---|---|---|
| R15 | The **chat** layer is reachable with almost no work from the app: a **gateway** (an OpenAI-compatible HTTP endpoint that records each call and forwards it to the model server), usable from any app in any language by changing its base URL, and the `chat()` function for Python apps. Both write the same records. | ✅ `chat()` and the gateway (`orchestra gateway`, port 8001) work. The gateway is made always-on by `launchd/install.sh`, and monitor-hub watches it (`/health`) and shows today's numbers (`/api/tile`) |
| R16 | The **agent** and **symphony** layers are used as a Python library. | ✅ agent |
| R31 | An app can ask **Claude** in place of the local model, by naming it: `model="claude:sonnet"`. Orchestra runs the `claude` command (Claude Code) on this Mac, signed in to my Claude plan, and records the call like any other. Claude is limited to **chat and reading the web** (search, opening a page): it can change nothing. It's never a default, since the prompt leaves this Mac. | ✅ `chat()` and the gateway, conversations included; what Claude looked up is kept in the record and shown in the UI; an agent with no tools of its own can run a session on it. ([build steps](#claude-build-steps-2026-12-10)). Agents with tools and symphony sessions: R32 |
| R32 | **Claude can use orchestra's tools**, so an agent with tools, and a symphony session, can run on it. Claude calls them during its call; orchestra runs each one, under the same rules as for the local model (the agent's tool list, the symphony's folders, approval, the sandbox), and records it. The agent's file decides what Claude can do: list only reading tools and it can change nothing. Web search is off for such an agent unless its file turns it on. | ✅ agents with tools and symphony sessions run on Claude, and a later turn is shown what earlier ones read. Writing and `bash` work too (run once with the real model, 2026-12-11); whether an agent on Claude gets them is its file's `tools:` list ([build steps](#claude-with-orchestras-tools-build-steps-2026-12-10)) |
| R33 | **The gateway runs symphony sessions for apps that aren't Python** (subroutiner, on the Mac's Python 3.9): open a symphony, start a session, take a turn, each one HTTP call. The app's `tools.py` runs in the gateway, and each tool is told its session and symphony. | done 2026-12-15 |
| R34 | **A note**: a message added to a session with no model call (`conv.note()`, or the gateway's `/notes`), for something that happened outside it: a reminder going out, a change someone confirmed. It shows in the session's history in order. | done 2026-12-15 |
| R35 | **A cut-off reply is never an agent's answer.** The turn ends as `cut_off` with no answer, and the cut-off text stays out of the conversation. An agent file's `max_tokens` caps each call, so endless thinking stops there. | done 2026-12-15 |
| R36 | **Compaction:** a session that grows past half its model's context window is sent as the system prompt, its oldest 3 messages, one summary of everything between, and its newest 3 (cut oldest-first if that is still too long). Nothing is deleted. One rule for every session, with nothing to set: the limit comes from the model's window, not from an agent file (an agent is a capability; a limit is implementation). | done 2026-12-18 |
| R17 | **Coverage:** every model call my apps make goes through orchestra (jewels, textbot, chaos). | 🟡 jewels and better-pixels (`chat()`). textbot since 2026-12-18: each person's chat is a session in their symphony, run by the gateway (R33). chaos's own code ran through the gateway unchanged (2026-11-21); switching it is one setting (`OMLX_BASE_URL`), not done yet |

## Entry points: three layers, each usable on its own

| # | Requirement | Status |
|---|---|---|
| R1 | A client can enter at any of three layers: **chat** (one model call), **agent** (a session: one conversation, with tools if its agent has them, working toward a task), or **symphony** (a group of sessions with shared information). | ✅ `chat()`, `new_conversation()`, and symphonies (`new_conversation(symphony=...)`) |
| R2 | No layer requires the one above it. A chat needs no session; an agent needs no symphony. | ✅ |
| R3 | Each layer is built on the one below: an agent's model calls are chats; a symphony's work is agent sessions. | ✅ agent → chat; a symphony's sessions are agent sessions |

## Records

| # | Requirement | Status |
|---|---|---|
| R4 | Every model call and tool run is recorded under its app, unless it's ephemeral (R5). Record format: [records.py](../src/orchestra/records.py). | ✅ |
| R5 | **Ephemeral** chats and sessions leave no record in orchestra: no log lines, no session files, no trace, and no scratchpad left behind. (What they do to a real workspace stays: that's the work.) | ✅ chats (`chat(ephemeral=True)`, `/<app>/ephemeral/v1`) and sessions (`new_conversation(ephemeral=True)`: a temporary folder outside orchestra, removed by `end()`, or when dropped, or at exit; a crash leaves it to the system's temp cleanup) |
| R30 | **Images sent inside a call aren't kept in its record** (a photo someone uploaded, say): the model gets the image, the record keeps a line saying what it was (`[image/jpeg, 48 KB, not kept]`) and everything else. This is the default, so privacy never depends on a call remembering to ask; a call can keep them. | ✅ `chat()` and the gateway; `chat(..., keep_images=True)` keeps them. A session's saved conversation still holds its images (it re-sends them each turn) |
| R6 | Symphonies are never ephemeral. | ✅ there's no way to make one |

## Sessions and symphonies

| # | Requirement | Status |
|---|---|---|
| R7 | A **session** is exactly one conversation, with its trace. | ✅ |
| R8 | A **symphony** is a long-lived folder of three things: its **sessions**, its own **content**, and **links** to things outside orchestra. It's general: any app can use one, and orchestra doesn't know what it's for. (A textbot contact, a coding project, a chaos night, a study course are all symphonies.) | ✅ |
| R19 | A symphony **owns its content**: files that last as long as it does and are deleted with it. Agents read and change them directly with tools, whenever they decide to; the app can read and write them too. | ✅ `content/...` for `read_file`/`write_file` and in bash commands alike |
| R27 | Content can be **static**: files in `content/static/` that agents can read but never change (only the app writes them), e.g. rules or source documents. | ✅ refused by the file tools and by bash's sandbox, whichever path reaches it (an unsandboxed bash can write it: that's what unsandboxed means) |
| R28 | A symphony session's **scratch** folder is temporary: drafts and work that shouldn't last. It isn't part of the symphony's content, and it's deleted when the app ends the session (`conv.end()`). | ✅ |
| R20 | Every symphony has a **`CONDUCTOR.md`**: the guide to how the symphony works and what it contains. The app writes the first version when the symphony is created; agents keep it current as content changes. It's loaded into every session, so it stays short. | ✅ agents change it with their file tools, and the overview asks them to keep it current |
| R18 | A symphony is **not self-contained**: **links** point to things that live outside orchestra (a project folder, a file, a message thread) instead of copying them in. Agents open links with tools. Each kind of link has a reader, and new kinds are added the way tools are. (A coding project is a symphony with a link to its folder: R9's workspace is a link.) | ✅ stored, listed, and opened: `open_link` for any kind, and a folder link is a named folder too (writable only if the link says so); an app adds kinds in `tools.py` (`LINK_KINDS`) |
| R21 | When a session starts, the agent gets `CONDUCTOR.md` in full, plus a list of the symphony's files, links, and past sessions. It opens anything else itself; past conversations can be opened, but aren't loaded automatically. | ✅ `Symphony.overview()`, pinned into each new session |
| R22 | A symphony lists **the agents its sessions use: any number**, and can add more later. Each session runs one of them, chosen when it starts (a chaos night: a planner and a builder; a coding project: a builder and a reviewer). Agents are referred to **by name**, so where their definitions come from can change (R26) without changing symphonies. | ✅ `new_conversation(agent, symphony=...)`; an agent it doesn't list is refused |
| R23 | **One session at a time** per symphony (for now): one of its sessions runs a turn at a time, and another's turn waits until it's done. | ✅ a file lock per turn (`turn_lock`); the system releases it if a process dies |
| R24 | Every model call and tool run in a symphony's sessions is recorded with the symphony's name. | ✅ records have a `symphony` field (format v2); a symphony's sessions fill it in for every model call and tool run |
| R25 | An **ephemeral session** in a symphony can read everything and change nothing, and records nothing (R5). | ✅ every folder and link is read-only to it except its own scratch; it isn't among the symphony's sessions |

## Seeing it

| # | Requirement | Status |
|---|---|---|
| R29 | A **UI** shows what orchestra holds, in a browser: every app, its calls, its sessions, its symphonies. **Show-only** for now: it starts nothing and changes nothing. It runs on this Mac only, since it shows every prompt and answer. | ✅ `orchestra ui` (port 8002): apps, their calls, one call opened, sessions, symphonies. Started by hand: not always-on yet |

## Workspaces and scratchpads (secondary)

Coding features. Kept as agreed, built when an app needs them.

| # | Requirement | Status |
|---|---|---|
| R9 | A **workspace** is a real folder *outside* `~/.orchestra` (a project meant to last). Orchestra never creates or deletes one; sessions and symphonies refer to it by path. | 🟡 `--workspace PATH` exists |
| R10 | A **scratchpad** is a folder orchestra creates *inside* `~/.orchestra` for work with no real home. Anything inside orchestra's storage where code is written is called a scratchpad. | ⬜ today's default "workspace" inside each session is really a scratchpad |
| R11 | An agent without tools gets neither a workspace nor a scratchpad. | ⬜ every session gets a folder today |
| R12 | Coding is **tools bound to a folder** (a workspace or a scratchpad). A conversation only knows it has a list of tools; it never owns or creates a folder. | ⬜ |

## Later: the agent builder

| # | Requirement | Status |
|---|---|---|
| R26 | An **agent builder**, its own piece apart from symphonies: a library of models, skills, tools, and prompts that can be put together into agents on demand, versioned, and saved. Symphonies and sessions refer to its agents by name. | ⬜ not designed yet |

## Apps

| # | Requirement | Status |
|---|---|---|
| R13 | Everything orchestra keeps is grouped by app: `~/.orchestra/<app>/`. Orchestra's own apps are named `orchestra-<name>`. | ✅ |
| R14 | jewels keeps working throughout. | ✅ so far |

## Kept from the current design

These hold for the new layers too:

- `app` is required on every call (records and sessions are grouped by it).
- Each kind of data has exactly one owner module (records → `records.py`, the trace → `tracer.py`, …).
- Only the provider holds a model client or knows the server's response format.
- The trace holds references and facts no record has, never copies ([decisions.md](decisions.md), 2026-10-24).
- Tool records say who approved each call: `auto-allow`, `auto-deny`, `human-allow`, `human-deny`.

## How we build

| # | Requirement |
|---|---|
| P1 | One small, verified step at a time; **one commit per step**. Say up front how many files a step touches. |
| P2 | Every step leaves everything working: tests, live tests, and jewels. |
| P3 | `visual_representation.md` and this file are updated in the same commit as the change. |

---

## Settled questions

Decided 2026-10-29:

- **Q1. A standalone session's scratchpad** goes inside the session's folder
  (`sessions/<id>/scratchpad/`): it belongs to that session and goes away with it.
- **Q2. An ephemeral session can run inside a symphony.** It records nothing, and (since
  2026-11-22) changes nothing in it: R25.
- **Q3. Entry points:** `chat()`, `agent()`, `symphony()`.
- **Q4. One entry point for agents,** one-shot or multi-turn: `agent(...)` returns a
  conversation; a one-shot task is `agent(...).turn(task)`.

Decided 2026-11-21:

- **Q5. A gateway call names its app in the URL:** `http://127.0.0.1:<port>/<app>/v1`, so any
  OpenAI client works with only a base-URL change.
- **Q6. A gateway call asks to be ephemeral in the URL too:** `/<app>/ephemeral/v1`.
- **Q7. The gateway is always on,** started at login like oMLX, so no app can forget to start
  it and go unrecorded.
- **Q8 (direction). In textbot, each contact is a symphony,** referring to that contact's
  iMessage history rather than storing a copy (R18). Details wait until symphonies are built.
  **Decided 2026-12-18:** the chat is kept, as one session in the person's symphony, beside their
  reminders' sessions ("i dont mind recording. sessions are recorded in imessage anyway"). The
  session grew without limit until compaction existed (R36, the same day).

Decided 2026-11-22 (workshopped together; replaces Q9):

- **Q9. Symphonies are general, not built around one app** (R8, R18–R25). textbot is one user:
  a contact's symphony keeps notes in its content and links to the iMessage thread.
- **Q11. Agents change a symphony's content and open its links themselves, with tools.** The app
  can also add and read content.
- **Q12. `CONDUCTOR.md`** is the one file always loaded (R20, R21).
- **Q13. One session at a time** per symphony for now (R23); running several at once is later.
- **Q15. Content is changed directly, not staged.** Agents write `content/` with tools; every write
  is recorded, and only one session runs at a time, so a copy-then-save step isn't worth the
  extra step a small model can forget. Add it later for review before changes stick, or for
  sessions running at once. The old per-session work folder becomes temporary scratch (R28).
- **Q16. Scratch goes away when the app ends the session,** `conv.end()`. An app that never calls it
  keeps the scratch. An ended session can be resumed, with an empty scratch.
- **Q14. A symphony isn't built around one agent:** it lists any number, and each session runs
  one (R22). Building agents is its own future piece (R26).

## Order of work (2026-11-21)

Replaces the plan in [state-and-direction.md](state-and-direction.md). One commit per step.

1. ~~jewels onto `chat()`~~ ✅
2. ✅ A sturdier chat layer, cut down by what the records show (4,657 calls by 2026-11-21):
   oMLX already splits reasoning out of the answer (no inline `<think>` in any of them), the
   slowest call took 83 s of the 600 s timeout, and `max_tokens` is already a `chat()` option.
   **Except when a reply is cut off while thinking:** then the unfinished thinking *is* the
   `content` (all 9 cut-off calls). Documented for apps (for-apps.md) rather than guessed at
   in code; textbot sent cut-off content as a text until 2026-12-18 (a cut-off turn now has no answer: R35).
   Also found: a late oMLX failure arrives as a 200 with only `{"error": ...}`; the provider
   now raises `ServerError` with the server's words (this was tonight's chaos crash).
   What was missing: retries existed but were the SDK's hidden default. Now set explicitly
   (2, as before) and documented. **Open:** timeouts are retried too, so a stuck call takes up
   to ~30 minutes to fail (Q10).
3. ✅ The gateway (R15): built, tested (live too), and ready to be always on (`launchd/`).
4. ✅ textbot through orchestra (R17), 2026-12-18: not by pointing its client at the gateway, but as a
   session per person in their symphony (textbot's `chat.py`). A cut-off turn has no answer, so
   unfinished thinking is no longer sent as a text.
5. ✅ Ephemeral `chat()` (R5), and on the gateway (Q6). Ephemeral sessions: with symphonies.
6. Symphonies (R8, R18–R25), in small steps; see the build steps below.
7. ✅ `orchestra log`: read records back (totals per app, an app's latest records, one record).

Later: chaos through the gateway (R17): verified with its own `server_models()` and `chat()`, but
its calls may take 900 s and the gateway gives the model server 600 s (Q10). Secondary:
scratchpads (R10–R12), the sandbox holes.

## Symphony build steps (2026-11-22)

One commit each; each leaves everything working.

1. ✅ **The symphony folder** (R8, R19, R20), with a list of agents (R22): create and open a symphony,
   `~/.orchestra/<app>/symphonies/<name>/` with `symphony.json`, a `content/` folder, and the
   app's first `CONDUCTOR.md`. No sessions yet.
2. ✅ **Records name their symphony** (R24).
3. ✅ **Sessions in a symphony** (R22): a conversation stored inside the symphony, running one of its agents.
4. ✅ **What a session starts with** (R21): `CONDUCTOR.md` plus the list of files, links, and past sessions.
5. **Content tools** (R19, R27, R28): a symphony session's tools see named folders: `content/`
   (read and change), `static/` (read only), `sessions/` (past sessions, read only), and `scratch/`
   (temporary). 5a ✅: tools learn named folders (`Folder`; a write into a read-only folder is refused
   whichever name reaches it). 5b-i ✅: a symphony session's `read_file`/`write_file` see the four, and
   its overview explains them. 5b-ii ✅: bash reaches them too; the sandbox lets it
   write content/ and scratch, never static/ or other sessions. In both, the most specific folder decides.
   5b-iii ✅: bash takes the file tools' paths (`cat content/plan.md`): it runs in a folder of shortcuts
   to the session's folders; each one's full path is also in a variable (`$CONTENT`).
   5c ✅: `conv.end()` deletes a symphony session's scratch (Q16).
6. **Links** (R18). 6a ✅: links stored in `symphony.json`, checked when added, listed in the overview;
   kinds `folder` and `file` (`links.py`). 6b ✅: agents open them (`open_link`; folder links are named
   folders for the file tools and bash). 6c ✅: apps add their own kinds, like tools (`LINK_KINDS` in
   `tools.py`, or `Project.at(..., extra_link_kinds=)`).
7. ✅ **One session at a time** (R23): per turn, so a session the app never ends can't block the symphony.
8. ✅ **Ephemeral sessions in a symphony** (R25), and ephemeral sessions anywhere (R5).

## UI build steps (2026-11-22)

Mocked up together first (three screens: an app's calls, one session, one symphony). No
JavaScript and no dependencies: Python's standard library serves pages built as text.

1. ✅ **Apps and calls**: `orchestra ui`; every app with its totals; an app's totals and latest calls.
2. ✅ **One call opened**: what was sent and what came back (thinking and the system prompt folded shut);
   a tool run's call and result; the whole record as stored.
3. ✅ **Sessions**: an app's sessions, and one session turn by turn, read from its trace: what was asked,
   each model call (thinking folded shut) and tool run in order, each linked to its record.
4. ✅ **Symphonies**: an app's symphonies, and one symphony: CONDUCTOR.md in full, its content files (each
   opens as text), its links, and its sessions, each turn by turn like any session.

## Claude build steps (2026-12-10)

Claude through the `claude` command, not Anthropic's API: it uses the plan's sign-in, with no key and
no per-token bill. The cost is that Claude Code runs its own tools, so orchestra's tools (and so its
agents and symphony sessions) can't be given to Claude this way yet.

1. ✅ **One plain call**: `chat(model="claude:<model>")` with system messages and one user message.
   Locked down (only web search and opening a page exist; none of this Mac's Claude Code setup is
   loaded; an empty temporary folder), checked after every call, recorded like any call.
2. ✅ **What Claude looked up**: each search and page it opened, with what it got back, is on the reply
   (`reply.ran`), in the record (`response.ran`) and on the call's page in the UI, before the answer.
   They aren't `tool` records: orchestra didn't run them.
3. ✅ **Conversations**: earlier turns are written into the prompt, each marked with who said it. An agent
   with no tools of its own (`model: claude:<model>`, `temperature: null`, `tools: []`) can run a session
   on Claude, saved and resumable like any session; starting it checks for the `claude` command instead of
   the local server's key. (Agents with tools, and symphony sessions, came later: R32.)
4. ✅ **The gateway**: a `claude:<model>` request works over HTTP and answers in the OpenAI shape; its model
   list adds `claude:haiku`, `claude:sonnet`, `claude:opus` and `claude:fable` when the command is installed;
   a request Claude can't take is a 400, the command failing is a 502. It still asks for the local server's key.

Not planned yet: orchestra's own tools for Claude (a symphony's read-only tools would be the first),
and images.

## Claude with orchestra's tools: build steps (2026-12-10)

The `claude` command runs its own loop, so it can't hand a tool call back to orchestra the way the
local model does. It can load tools from a small server, though, and call them itself. So for the
length of one call, orchestra serves the caller's tools to the command and runs each one when asked.
Decided 2026-12-10: reading tools first; web search a line in the agent's file, off by default; one
model record per turn (Claude Code runs the whole turn as one call), with a `tool` record per tool run.

1. ✅ **`chat()` with tools**: `chat(model="claude:<model>", tools=[...], run_tool=fn)`. Orchestra serves the
   tools on this Mac only, behind a secret, for that one call; Claude calls them; `fn` runs each and
   returns its result. `reply.ran` lists what ran and who ran it. `web=` says whether Claude also gets
   its own web tools (by default: only when it's given no tools). Over the gateway, tools are still refused.
2. ✅ **Sessions**: the agent loop passes its tools this way, so an agent with tools, and a symphony
   session, runs on Claude. A turn is one step: each tool run is recorded (a `tool` record whose parent is
   the turn's one model call) and traced as it happens, so in the trace and on the session's page the
   tool runs come before the model call. `web: true` in the agent's file adds Claude's web tools.
   A symphony can mix agents: some on the local model, some on Claude.
3. ✅ **Memory across turns**: `reply.messages` is everything a reply adds to the conversation: for Claude,
   the tools that ran and their results, in the shape a local model's have, then the answer. The agent
   loop saves those, and the next turn's prompt writes each earlier tool out with what it returned. A
   conversation begun with the local model can go on with Claude.

An agent on Claude that writes (`write_file`) or runs `bash` works by the same rules; giving one those tools is a decision per agent, made in its file.

## Open questions

- **Q10. Timeouts.** (a) Should a timed-out call be retried? Today (the SDK's default) it is,
  twice, so a stuck call fails after up to 3 × 600 s. Options: keep it; a shorter timeout; or
  retry connection errors and 5xx but not timeouts. (b) chaos allows a call 900 s (16K-token
  replies at ~32 tokens/s), longer than orchestra's 600 s, so through the gateway its longest
  calls would get a 504. Raise orchestra's timeout, or let a caller ask for a longer one.
  Evidence (chaos's own logs, 48 nights, 8,672 replies; time since the previous event): median
  12 s, p90 77 s, p99 413 s, longest 834 s. 7 took over 600 s; none over 900 s.
