# Using orchestra from an app

How another project (jewels, chaos, anything new) gets model calls through orchestra.
Orchestra works like a service provider for your apps: an app says who it is and asks
for a call; orchestra makes the call and keeps a record of it. Every call any app makes
ends up in one place, `~/.orchestra/`, one folder per app, in one format.

## 1. Add orchestra to the app

In the app's `pyproject.toml` (uv):

```toml
[project]
dependencies = ["orchestra"]

[tool.uv.sources]
orchestra = { path = "../../harness", editable = true }   # path to this repo from the app's folder
```

Then `uv sync`. Editable means the app always runs this repo's current code.

Orchestra only **reads** `OMLX_API_KEY` (and optionally `OMLX_BASE_URL`) from the
environment; loading them is the app's job. For example, jewels loads this repo's `.env`:
`load_dotenv(Path("~/projects/harness/.env").expanduser())`.

## 2. Pick an app name

Every call needs `app=`: it's how records are grouped, and the folder they go in
(`~/.orchestra/<app>/`). Use the project's short name: `"jewels"`, `"chaos"`.
Plain names only (letters, digits, `.`, `_`, `-`). Names starting with `orchestra-` are
orchestra's own (`orchestra-cli`, `orchestra-test`); don't use them for an app.

## 3. Make calls

**One model call, no agent:** `chat()`.

```python
from orchestra import chat

reply = chat(
    app="jewels",
    model="Qwen3.8-27B-MLX-8bit",
    messages=[{"role": "system", "content": "..."}, {"role": "user", "content": idea}],
    temperature=0.4,                         # optional; also max_tokens, tools
    metadata={"job": job_id, "idea": idea},  # optional: your own data, kept with the record
)
reply.content        # the answer (None if the model only asked for tools)
reply.reasoning      # the model's thinking, if the server split it out
reply.tool_calls     # [{"id", "type", "function": {"name", "arguments"}}], or []
reply.finish_reason  # "stop", "tool_calls", or "length" (cut off: raise max_tokens, and see below)
reply.usage          # {"prompt", "completion", "cached"} tokens
reply.id             # this call's record id (None for an ephemeral call: there's no record)
reply.message        # the reply as an assistant message, to append for the next call
reply.raw            # the server's whole response, exactly as sent (not recorded; the gateway passes it on)
```

An app running **its own loop** (its own tools, like chaos) calls `chat()` each step and
appends `reply.message`, then a `{"role": "tool", ...}` message per tool call. Pass
`parent=` or `session=` (any id string of yours) if you want records linked, and `symphony=` (a
symphony's name) if the call is part of one.

**An orchestra agent** (an `agents/<name>.md` in the app, with orchestra's loop, tools,
sessions, and sandbox): `new_conversation()`.

```python
from orchestra.config import Project
from orchestra.orchestrator import new_conversation

conv = new_conversation("artist", app="jewels", project=Project.at(APP_ROOT))  # APP_ROOT holds agents/
answer = conv.turn(idea).answer
conv.session.id      # the session; every model call it makes is recorded with this id
```

**From any language, with no orchestra code: the gateway.** Point the app's OpenAI-style
client (or plain HTTP) at `http://127.0.0.1:8001/<app>/v1` instead of the model server, with
the same API key. Each call is recorded under `<app>` exactly as `chat()` would record it.
For textbot that's only its `OMLX_BASE_URL` setting: `http://127.0.0.1:8001/textbot/v1`.

```bash
curl http://127.0.0.1:8001/textbot/v1/chat/completions -H "Authorization: Bearer $OMLX_API_KEY" \
  -d '{"model": "Qwen3.8-27B-MLX-8bit", "messages": [{"role": "user", "content": "hi"}], "metadata": {"contact": "c1"}}'
```

The response is the model server's, unchanged, and its `X-Orchestra-Record` header is the
record's id (like `reply.id`). `metadata` is the same as `chat()`'s: kept, never sent on.
The gateway takes `model`, `messages`, `temperature`, `max_tokens`, `tools`, `metadata`, and
`stream: false`; anything else is refused with a 400 that says so. Details: the README.

**Images aren't kept.** An image you send inside a message (an `image_url` part holding the
image itself, as a `data:` URL) goes to the model as given, but the record keeps only a line
saying what it was: `[image/jpeg, 48 KB, not kept]`. The text, the reply, usage and your
metadata are recorded as always. You don't have to do anything: this is the default, through
`chat()` and the gateway alike. To keep images in the record (generated ones you want to
study later, say): `chat(..., keep_images=True)`. A link to an image (`https://...`) is
recorded as it is.

**Calls that shouldn't be kept: ephemeral.** `chat(..., ephemeral=True)`, or the gateway path
`/<app>/ephemeral/v1`, makes the call and keeps nothing: no record, no log line (the gateway
leaves it out of its own log too), and `reply.id` is `None`. It's opt-in per call; the default
is always to record. Use it for what you'd rather not have on disk at all; the cost is that the
call can't be looked at or trained on later.

**A cut-off reply isn't an answer.** When `finish_reason` is `"length"`, the model ran out of
`max_tokens`, and if that happened while it was still thinking, oMLX returns the unfinished
thinking as `content` (with no `reasoning`): all 9 cut-off calls recorded by 2026-11-21 were
like that. Don't show or send that content; treat it as a failure (jewels falls back to the
idea as written) or ask again with a higher `max_tokens`. In an agent's turn orchestra does this
for you: the turn's outcome is `"cut_off"`, its answer is `""`, and the cut-off text never joins
the conversation. An agent file may set `max_tokens:` to cap each of its model calls, so a model
that thinks without end stops there instead of running for minutes.

**Sessions in a symphony** (a long-lived folder many sessions share: requirements R8):

```python
from orchestra.links import FOLDER
from orchestra.symphony import Symphony
symphony = Symphony.create("project-x", app="myapp", agents=["planner", "builder"], conductor="# Project X\n...")
conv = new_conversation("planner", app="myapp", project=Project.at(APP_ROOT), symphony=symphony)
answer = conv.turn("Plan the first step.").answer
symphony.content_dir        # the symphony's own files; CONDUCTOR.md is the guide to it
```

Each session runs one of the symphony's agents (`symphony.add_agent(...)` adds more), is kept in
the symphony's folder, and its records name the symphony. Its tools see the symphony's folders
by name: `content/` (read and change), `static/` (read only; the app writes `symphony.static_dir`),
`sessions/` (past sessions, read only), and `scratch/` (temporary). Call `conv.end()` when the
session is done: that deletes its scratch. Links point outside orchestra
(`symphony.add_link("code", FOLDER, "~/projects/x", writable=True)`); agents open them with
`open_link`, and a folder link is a folder for their file tools too. One session's turn runs at a
time; another waits. `new_conversation(..., ephemeral=True)` keeps and records nothing, and in a
symphony can read everything but change nothing; call `conv.end()` to remove it.

**Symphony sessions without Python: the gateway runs them.** An app in another language, or on
an older Python, asks the always-on gateway to run its sessions. The session's turn runs inside
the gateway; the app gets the answer back. Same key as every gateway call.

```bash
G=http://127.0.0.1:8001/myapp/symphonies; H="Authorization: Bearer $OMLX_API_KEY"
# make the symphony if it isn't there (safe to repeat)
curl $G -H "$H" -d '{"name": "ana", "agents": ["helper"], "conductor": "# Ana\n..."}'
# a new session, and its first turn. project: the full path of the app's folder, the one with agents/
curl $G/ana/sessions -H "$H" -d '{"agent": "helper", "project": "/Users/me/projects/myapp", "message": "hi"}'
#   -> {"session": "2026-12-15T02-38-09_helper_6e34", "answer": "...", "outcome": "answered"}
# one more turn of that session
curl $G/ana/sessions/<id>/turns -H "$H" -d '{"message": "and then?"}'
# a message added to the session with no model call
curl $G/ana/sessions/<id>/notes -H "$H" -d '{"text": "Sent Tue 8:00 AM: gym"}'
```

- `outcome` is `"answered"`, or why there is no answer to use: `"cut_off"` (above), `"max_steps"`.
  Use `answer` only when it is `"answered"`.
- **A note** is for something that happened outside the session which its later turns should
  know. It is kept as the agent's own message, shows in the session's history in order, and
  waits its turn like a turn does. As a library: `conv.note("...")`.
- **The app's own tools** come from `tools.py` in that project folder, as always, and run inside
  the gateway's process, not the app's. A tool that needs the app calls it over HTTP. Each tool
  is told where it runs: `context.session` (the session's id) and `context.symphony` (its
  name). Decide who a call is for from those, never from the model's arguments.
- An app can only reach its own sessions: a session id under another app's name is a 404.

**Long sessions are compacted, and there is nothing to set.** A session sends its whole
conversation on every call. Once a call uses more than half its model's context window, the
model is from then on sent the system prompt, the session's oldest 3 messages, one summary of
everything between, and the newest 3 messages (plus what follows). The session's file keeps
every message; only what the model reads changes. So an app can keep one session going for as
long as it likes (textbot keeps one per person), but must not count on the model remembering
the middle of a long conversation word for word. The rule is in orchestra's README,
"Compaction".

### Asking Claude instead of the local model

Name a model `claude:<model>` (`claude:haiku`, `claude:sonnet`, `claude:opus`) and Claude answers,
through the `claude` command on this Mac:

```python
reply = chat(app=APP, model="claude:sonnet", messages=[
    {"role": "system", "content": "Answer in one paragraph."},
    {"role": "user", "content": "What changed in the latest Python release?"},
])
```

Before an app uses it:

- **The prompt leaves this Mac** and goes to Anthropic. Don't send anything the app promised to keep
  here (a photo, a message). Use it only where the app chose it on purpose, never as a fallback.
- **It counts against the Claude plan** the command is signed in to, which has limits.
- **Claude can search the web and open pages, and nothing else.** It can't read or change files, and it
  can't use your tools unless you run them for it (below).
- **Text only.** `temperature`, `max_tokens`, images, and a conversation with tool calls or tool
  results in it raise `orchestra.providers.claude_cli.NotSupported` (recorded, then raised).
- **Your own tools work, differently from the local model.** The local model answers with
  `reply.tool_calls` and you run them and call again. Claude can't hand a call back, so you give
  `chat()` a function that runs one, and Claude calls it during the call:

  ```python
  def run_tool(call, parent):      # call: {"id", "type", "function": {"name", "arguments"}}; parent: this call's record id
      arguments = json.loads(call["function"]["arguments"])
      return my_tools[call["function"]["name"]](**arguments)   # the result, as text

  reply = chat(app=APP, model="claude:sonnet", messages=[...], tools=[...], run_tool=run_tool)
  reply.content, reply.ran         # the final answer; and each tool that ran, with "ran_by": "orchestra"
  ```

  What your tool may do is yours to decide, in `run_tool`. Given tools, Claude doesn't also search the
  web unless you pass `web=True` (and `web=False` turns the web off for a call without tools). Without
  `run_tool`, and through the gateway, `tools` is refused.
- **A conversation works:** send system messages, then user and assistant messages in turn, ending with
  a user message, as with the local model. Orchestra writes the earlier turns into one prompt for Claude.
  To keep what Claude looked up (or read with your tools) in the conversation, append `reply.messages`,
  a list, instead of `reply.message`: it holds those tool calls and results, then the answer.
- **Sessions and symphonies:** an agent whose file says `model: claude:sonnet` and `temperature: null`
  runs on Claude, with its tools: Claude calls them, orchestra runs and records them, and the same rules
  apply (the file's `tools:` list, the symphony's folders, approval). Add `web: true` to the file for web
  search. One symphony can have agents on Claude and agents on the local model. For now, give an agent on
  Claude reading tools only (`read_file`, `open_link`): what's in a symphony's `content/` that it reads
  leaves this Mac.
- **Through the gateway:** the same, with `"model": "claude:sonnet"` in the body; the answer comes back in
  the usual OpenAI shape, and `GET /<app>/v1/models` lists `claude:haiku`, `claude:sonnet`, `claude:opus`
  and `claude:fable`. Don't send `temperature` or `max_tokens` (a 400 says which). What Claude looked up
  is in the record (`X-Orchestra-Record` gives its id), not in the HTTP answer. The key is still the
  local server's.
- **What it looked up comes back with the answer:** `reply.ran` is a list, in order, of each search and
  each page it opened: `{"tool": "WebSearch", "input": {"query": ...}, "result": "...", "failed": False}`.
  It's empty when Claude answered from what it knows, and always empty for the local model.
- **The record is the same,** plus that list (`response.ran`). `reply.model` is Claude's full model name.

## 4. What `metadata` is for

Anything about the call that only your app knows and you'd want later: the job or
request id, the user's original input, which feature asked, the candidate number. It
must be a dict that can be stored as JSON. Orchestra stores it exactly as given and
never reads it.

What *isn't* about a model call (your HTTP requests, your job queue, your own progress)
stays in your app's own logs. To connect the two, write `reply.id` into your own log
line: `print(f"job {job_id}: {reply.content!r} (call {reply.id})")`.

## 5. Where calls go, and what a record holds

```text
~/.orchestra/<app>/log/2026-10-24.jsonl     one line per call, appended
~/.orchestra/<app>/sessions/<id>/            an agent's sessions (new_conversation)
```

Each record has the full request (exactly what was sent), the full response (reasoning
included), token usage, timing, your `metadata`, and which orchestra code ran. A call
that fails is recorded too, with its `error`. An agent's tool runs are records too, saying
who approved each one (`auto-allow`, `auto-deny`, `human-allow`, `human-deny`), and its
session's `trace.jsonl` lists every record id in order. The format is defined in one place:
[`src/orchestra/records.py`](../src/orchestra/records.py).

## 6. Errors

| When | What you get |
|---|---|
| bad `app` name, `metadata` not a JSON-storable dict | `ValueError`, before any model time is spent; nothing recorded |
| `OMLX_API_KEY` not set | `orchestra.providers.MissingAPIKey`, recorded, then raised |
| the server fails, times out, or you press Ctrl-C | the original exception, recorded, then raised |
| the server answers with an error instead of a reply (oMLX, when it fails late: e.g. `max_tokens` ran out in the middle of a tool call) | `orchestra.providers.ServerError`, with the server's own message and code, recorded, then raised (through the gateway: a 500 with the server's error) |
| a Claude call fails: the `claude` command isn't installed or signed in, ran over 600 seconds, or reported an error | `orchestra.providers.ClaudeError`, with the command's own message, recorded, then raised |
| a Claude call asks for something the command can't do (above) | `orchestra.providers.claude_cli.NotSupported` (a `ClaudeError`), recorded, then raised |

Calls are safe from several threads at once.

## 7. Not there yet

- **Retries are the openai SDK's:** each call is retried up to 2 times on connection
  errors, timeouts, and 408/409/429/5xx responses, 0.5 to 8 seconds apart, and each attempt
  may take up to 600 seconds. So a call that keeps timing out fails only after ~30 minutes.
  The record shows the whole call (its `seconds` include any retries), not each attempt.
  Catch errors and fall back (jewels uses the idea as written).
- **Reading records back** is `orchestra log` (totals per app, an app's latest, one record by id).
  Nothing more yet: no search, no per-session tree.
- **Text models only.** Image generation (`image()`) is planned, recorded the same way.

## Checklist for a new app

1. Add the dependency (section 1) and load `OMLX_API_KEY` into the environment.
2. Choose its `app` name.
3. Use `chat()` (or the gateway, from any language) for single calls, `new_conversation()` for
   agents; pass `metadata` with your ids.
4. Log `reply.id` (or `conv.session.id`) next to your own records of the same work.
5. When this guide changes the API, check the apps that use it (today: jewels and better-pixels
   through `chat()`).
