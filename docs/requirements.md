# Requirements

What orchestra must do, as agreed. This is the list we build against: every change should
trace back to a requirement here, and a requirement changes only by editing this file.
Why things are the way they are: [decisions.md](decisions.md).

**Status:** ✅ done · 🟡 partly · ⬜ not yet

---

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
| R5 | **Ephemeral** chats and sessions leave no record in orchestra: no log lines, no session files, no trace, and no scratchpad left behind. (What they do to a real workspace stays: that's the work.) | ⬜ |
| R6 | Symphonies are never ephemeral. | ⬜ |

## Sessions and symphonies

| # | Requirement | Status |
|---|---|---|
| R7 | A **session** is exactly one conversation, with its trace. | ✅ |
| R8 | A **symphony** holds any number of sessions, plus what they share: to start, the agent and the folder its tools work in; later, shared notes. | ⬜ |

## Workspaces and scratchpads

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

## Open questions

None right now.
