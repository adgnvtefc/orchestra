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
| R15 | The **chat** layer is reachable with almost no work from the app: a **gateway** (an OpenAI-compatible HTTP endpoint that records each call and forwards it to the model server), usable from any app in any language by changing its base URL, and the `chat()` function for Python apps. Both write the same records. | 🟡 `chat()` and the gateway (`orchestra gateway`, port 8001) work; always-on is ready (`launchd/install.sh`) but not installed |
| R16 | The **agent** and **symphony** layers are used as a Python library. | ✅ agent |
| R17 | **Coverage:** every model call my apps make goes through orchestra (jewels, textbot, chaos). | 🟡 jewels and better-pixels (`chat()`). textbot's and chaos's own code ran through the gateway unchanged (2026-11-21); switching each is one setting (`OMLX_BASE_URL`), not done yet |

## Entry points: three layers, each usable on its own

| # | Requirement | Status |
|---|---|---|
| R1 | A client can enter at any of three layers: **chat** (one model call), **agent** (a session: one conversation, with tools if its agent has them, working toward a task), or **symphony** (a group of sessions with shared information). | 🟡 chat and agent exist; symphony doesn't |
| R2 | No layer requires the one above it. A chat needs no session; an agent needs no symphony. | 🟡 true today, since symphonies don't exist yet |
| R3 | Each layer is built on the one below: an agent's model calls are chats; a symphony's work is agent sessions. | ✅ agent → chat |

## Records

| # | Requirement | Status |
|---|---|---|
| R4 | Every model call and tool run is recorded under its app, unless it's ephemeral (R5). Record format: [records.py](../src/orchestra/records.py). | ✅ |
| R5 | **Ephemeral** chats and sessions leave no record in orchestra: no log lines, no session files, no trace, and no scratchpad left behind. (What they do to a real workspace stays: that's the work.) | 🟡 chats: `chat(ephemeral=True)` and `/<app>/ephemeral/v1`; sessions not yet |
| R6 | Symphonies are never ephemeral. | ⬜ |

## Sessions and symphonies

| # | Requirement | Status |
|---|---|---|
| R7 | A **session** is exactly one conversation, with its trace. | ✅ |
| R8 | A **symphony** holds any number of sessions, plus what they share: to start, the agent and the folder its tools work in; later, shared notes. | ⬜ |
| R18 | A symphony is **not self-contained**: it can refer to artifacts that live outside orchestra (e.g. a contact's iMessage history) instead of copying them in. | ⬜ |

## Workspaces and scratchpads (secondary)

Coding features. Kept as agreed, built when an app needs them.

| # | Requirement | Status |
|---|---|---|
| R9 | A **workspace** is a real folder *outside* `~/.orchestra` (a project meant to last). Orchestra never creates or deletes one; sessions and symphonies refer to it by path. | 🟡 `--workspace PATH` exists |
| R10 | A **scratchpad** is a folder orchestra creates *inside* `~/.orchestra` for work with no real home. Anything inside orchestra's storage where code is written is called a scratchpad. | ⬜ today's default "workspace" inside each session is really a scratchpad |
| R11 | An agent without tools gets neither a workspace nor a scratchpad. | ⬜ every session gets a folder today |
| R12 | Coding is **tools bound to a folder** (a workspace or a scratchpad). A conversation only knows it has a list of tools; it never owns or creates a folder. | ⬜ |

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
- **Q2. An ephemeral session can run inside a symphony.** It records nothing, but works in the
  symphony's folder.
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

## Order of work (2026-11-21)

Replaces the plan in [state-and-direction.md](state-and-direction.md). One commit per step.

1. ~~jewels onto `chat()`~~ ✅
2. ✅ A sturdier chat layer, cut down by what the records show (4,657 calls by 2026-11-21):
   oMLX already splits reasoning out of the answer (no inline `<think>` in any of them), the
   slowest call took 83 s of the 600 s timeout, and `max_tokens` is already a `chat()` option.
   **Except when a reply is cut off while thinking:** then the unfinished thinking *is* the
   `content` (all 9 cut-off calls). Documented for apps (for-apps.md) rather than guessed at
   in code; textbot sends cut-off content as a text (flagged).
   Also found: a late oMLX failure arrives as a 200 with only `{"error": ...}`; the provider
   now raises `ServerError` with the server's words (this was tonight's chaos crash).
   What was missing: retries existed but were the SDK's hidden default. Now set explicitly
   (2, as before) and documented. **Open:** timeouts are retried too, so a stuck call takes up
   to ~30 minutes to fail (Q10).
3. ✅ The gateway (R15): built, tested (live too), and ready to be always on (`launchd/`).
4. 🟡 textbot through the gateway (R17): verified with its own `ask_model`, unchanged; switching it
   is `OMLX_BASE_URL=http://127.0.0.1:8001/textbot/v1` where it's started. Decide first: it sends
   cut-off replies (the model's unfinished thinking) as texts.
5. ✅ Ephemeral `chat()` (R5), and on the gateway (Q6). Ephemeral sessions: with symphonies.
6. Symphonies, designed around shared notes first (R8), driven by textbot.
7. ✅ `orchestra log`: read records back (totals per app, an app's latest records, one record).

Later: chaos through the gateway (R17): verified with its own `server_models()` and `chat()`, but
its calls may take 900 s and the gateway gives the model server 600 s (Q10). Secondary:
scratchpads (R10–R12), the sandbox holes.

## Open questions

- **Q10. Timeouts.** (a) Should a timed-out call be retried? Today (the SDK's default) it is,
  twice, so a stuck call fails after up to 3 × 600 s. Options: keep it; a shorter timeout; or
  retry connection errors and 5xx but not timeouts. (b) chaos allows a call 900 s (16K-token
  replies at ~32 tokens/s), longer than orchestra's 600 s, so through the gateway its longest
  calls would get a 504. Raise orchestra's timeout, or let a caller ask for a longer one.
  Evidence (chaos's own logs, 48 nights, 8,672 replies; time since the previous event): median
  12 s, p90 77 s, p99 413 s, longest 834 s. 7 took over 600 s; none over 900 s.
- **Q9. What exactly does a textbot symphony hold?** Likely the contact's notes plus a reference
  to their iMessage history. Decide before building symphonies.
