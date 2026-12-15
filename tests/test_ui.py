"""interfaces/ui.py and pages.py: the show-only web page. Each test runs a real UI server on a
free port over a temp ~/.orchestra, and reads its pages over HTTP."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from orchestra import orchestrator, records
from orchestra.interfaces import ui
from tests.fakes import FakeClient, call, reply, use_model
from tests.test_orchestrator import YES, agents_dir, write_agent  # noqa: F401 (agents_dir is a fixture)
from tests.test_records import chat_record


@pytest.fixture
def url():
    server = ui.make_server(port=0)  # 0: any free port
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url, path="/", host=None):
    """GET a page; returns (status, headers, text)."""
    request = urllib.request.Request(url + path, headers={"Host": host} if host else {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.headers, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read().decode()


def asking(text):
    return {"model": "m", "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": text}]}


@pytest.fixture
def logged():
    """jewels: two calls (one cut off) and a tool run; textbot: one failed call."""
    made = [chat_record(app="jewels", time="2026-11-20T10:00:00.000", request=asking("Describe a storm glass")),
            chat_record(app="jewels", time="2026-11-21T10:00:00.000", request=asking("Describe a paper moon"),
                        response={"finish_reason": "length"}, usage={"prompt": 1234, "completion": 512, "cached": 0}),
            chat_record(app="textbot", time="2026-11-21T11:00:00.000", error="TimeoutError: slow", response=None, usage=None)]
    tool = {**records.start("tool", app="jewels"), "time": "2026-11-21T10:00:05.000", "seconds": 0.25, "approval": "human-allow"}
    records.save(tool)
    return made + [tool]


class TestHome:
    def test_lists_every_app_with_its_totals(self, url, logged):
        status, headers, page = get(url)
        assert status == 200 and headers["Content-Type"] == "text/html; charset=utf-8"
        assert '<td class=name><a href="/jewels">jewels</a></td><td class=num>2</td><td class=num>1</td><td class=num>1,244</td>' in page
        assert '<span class="pill warn">1 cut off</span>' in page
        assert '<a href="/textbot">textbot</a>' in page and '<span class="pill bad">1 error</span>' in page
        assert "2026-11-21 11:00" in page  # textbot's last call

    def test_with_no_records_yet(self, url):
        status, _, page = get(url)
        assert status == 200 and "No records yet." in page

    def test_health(self, url):
        assert get(url, "/health")[::2] == (200, "ok")


class TestCalls:
    def test_an_apps_totals_and_calls_newest_first(self, url, logged):
        status, _, page = get(url, "/jewels")
        assert status == 200
        assert "<div class=metric><span>Calls</span><b>2</b></div>" in page
        assert "<div class=metric><span>Cut off</span><b>1</b></div>" in page
        assert '<a href="/jewels" class=here>jewels</a>' in page  # marked in the list of apps
        rows = page.split("<tr>")[2:]  # after the table's heading row
        assert "2026-11-21 10:00:05" in rows[0] and "tool run" in rows[0] and "<span class=pill>tool</span>" in rows[0]
        assert f'<a href="/jewels/calls/{logged[1]["id"]}">Describe a paper moon</a>' in rows[1]
        assert "<td class=num>1,234</td><td class=num>512</td>" in rows[1]
        assert '<span class="pill warn">cut off</span>' in rows[1]
        assert "Describe a storm glass" in rows[2] and "pill" not in rows[2]
        assert "All 3 records." in page

    def test_a_failed_call(self, url, logged):
        page = get(url, "/textbot")[2]
        assert '<span class="pill bad">error</span>' in page and "<div class=metric><span>Errors</span><b>1</b></div>" in page

    def test_only_the_latest_unless_asked_for_all(self, url, monkeypatch):
        monkeypatch.setattr(ui, "LATEST", 2)
        for minute in range(3):
            chat_record(app="jewels", time=f"2026-11-20T10:0{minute}:00.000", request=asking(f"idea {minute}"))
        page = get(url, "/jewels")[2]
        assert "idea 2" in page and "idea 1" in page and "idea 0" not in page
        assert 'The latest 2 of 3 records. <a href="/jewels?all">' in page
        assert "<b>3</b>" in page  # the totals are over every record, not only those listed
        everything = get(url, "/jewels?all")[2]
        assert "idea 0" in everything and "All 3 records." in everything

    def test_what_was_asked_is_one_short_line(self, url):
        chat_record(app="jewels", request=asking("first line\nsecond line " + "x" * 300))
        page = get(url, "/jewels")[2]
        assert "first line second line x" in page and "x" * 200 not in page and "…" in page

    def test_text_from_a_record_is_shown_never_run(self, url):
        chat_record(app="jewels", request=asking("<script>alert(1)</script>"))
        status, headers, page = get(url, "/jewels")
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page and "<script>" not in page
        assert headers["Content-Security-Policy"] == "default-src 'none'; style-src 'unsafe-inline'"
        assert headers["Cache-Control"] == "no-store"


class TestOneCall:
    def test_a_model_call_shows_what_was_sent_and_what_came_back(self, url):
        request = {"model": "m", "temperature": 0.3, "max_tokens": 64, "messages": [
            {"role": "system", "content": "Be brief."}, {"role": "user", "content": "List the files"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
            {"role": "user", "content": [{"type": "text", "text": "and now?"}]}],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}]}
        response = {"content": "One file: a.txt", "reasoning": "It listed one.", "finish_reason": "stop",
                    "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"command": "pwd"}'}}]}
        record = chat_record(request=request, response=response, usage={"prompt": 1234, "completion": 9, "cached": 1000},
                             metadata={"job": "3f2a"}, session="s1", symphony="project-x")
        status, _, page = get(url, f"/jewels/calls/{record['id']}")
        assert status == 200 and f"<h1>{record['id']} </h1>" in page
        for fact in ("Model <b>m</b>", "Tokens in <b>1,234 (1,000 cached)</b>", "Tokens out <b>9</b>", "Took <b>2.0s</b>",
                     'Session <b><a href="/jewels/symphonies/project-x/sessions/s1"><u>s1</u></a></b>',
                     'Symphony <b><a href="/jewels/symphonies/project-x"><u>project-x</u></a></b>'):
            assert fact in page
        assert "<h2>What was sent (temperature 0.3, max_tokens 64)</h2>" in page
        assert "<summary>system prompt (9 characters)</summary><pre class=words>Be brief.</pre>" in page  # folded shut
        assert '<div class="block quiet"><span class=label>user</span><pre class=words>List the files</pre>' in page
        assert "→ bash {&quot;command&quot;: &quot;ls&quot;}" in page  # an earlier turn's tool call
        assert "<span class=label>tool</span><pre class=words>a.txt</pre>" in page
        assert "&quot;text&quot;: &quot;and now?&quot;" in page  # content given as parts is shown as it was sent
        assert "<summary>tools offered: bash</summary>" in page
        assert "<h2>What came back (finished: stop)</h2>" in page
        assert "<summary>thinking (14 characters)</summary><pre class=words>It listed one.</pre>" in page
        assert "<span class=label>answer</span><pre class=words>One file: a.txt</pre>" in page
        assert "<span class=label>asked to run bash</span><pre>{\n  &quot;command&quot;: &quot;pwd&quot;\n}</pre>" in page
        assert "(metadata)</h2><div class=block><pre>{\n  &quot;job&quot;: &quot;3f2a&quot;\n}</pre>" in page
        assert "<summary>As stored</summary>" in page and "&quot;outcome&quot;" not in page  # the record itself, nothing added

    def test_what_the_model_ran_by_itself_is_shown_before_the_answer(self, url):
        # Claude's own web searches (providers/claude_cli.py): inside the one call, not tool records.
        long = "x" * 1300
        record = chat_record(request=asking("Newest Python?"), response={"content": "3.15", "finish_reason": "stop", "ran": [
            {"tool": "WebSearch", "input": {"query": "newest <python>"}, "result": "Links: python.org", "failed": False},
            {"tool": "WebFetch", "input": {"url": "https://python.org"}, "result": long, "failed": False},
            {"tool": "WebFetch", "input": {"url": "https://nowhere.invalid"}, "result": "Could not resolve host", "failed": True},
            {"tool": "WebSearch", "input": {"query": "cut short"}, "result": None, "failed": False},
            {"id": "t5", "tool": "read_file", "ran_by": "orchestra", "input": {"path": "content/plan.md"}, "result": "Blue.", "failed": False}]})
        _, _, page = get(url, f"/jewels/calls/{record['id']}")
        assert ("<div class=\"block\"><span class=label>ran by the model itself · WebSearch</span>"
                "<pre>{\n  &quot;query&quot;: &quot;newest &lt;python&gt;&quot;\n}</pre>"
                "<span class=label>result</span><pre class=words>Links: python.org</pre></div>") in page
        assert f"<details><summary>result (1,300 characters)</summary><pre class=words>{long}</pre></details>" in page  # folded shut
        assert '<div class="block bad"><span class=label>ran by the model itself · WebFetch · failed</span>' in page
        assert "<span class=label>no result</span>" in page
        assert page.index("ran by the model itself") < page.index("<span class=label>answer</span>")
        assert '<span class=label>run by orchestra, during the call · read_file</span>' in page  # one of the caller's tools

    def test_a_call_of_a_session_outside_any_symphony_links_to_it(self, url):
        record = chat_record(session="s1")
        assert 'Session <b><a href="/jewels/sessions/s1"><u>s1</u></a></b>' in get(url, f"/jewels/calls/{record['id']}")[2]

    def test_an_image_kept_in_a_record_is_named_not_dumped(self, url):
        photo = "data:image/jpeg;base64," + "A" * 65536
        record = chat_record(request={"model": "m", "messages": [
            {"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": photo}}]}]})
        page = get(url, f"/jewels/calls/{record['id']}")[2]
        assert page.count("[image/jpeg, 48 KB, not shown]") == 2 and "AAAA" not in page  # in the messages and in "as stored"
        assert "What is this?" in get(url, "/jewels")[2]  # the row still says what was asked

    def test_a_failed_call(self, url, logged):
        page = get(url, f"/textbot/calls/{logged[2]['id']}")[2]
        assert '<span class="pill bad">error</span></h1>' in page
        assert '<div class="block bad"><span class=label>Error</span><pre>TimeoutError: slow</pre>' in page
        assert "Nothing: the call failed." in page and "(metadata)" not in page

    def test_a_cut_off_tool_call_is_shown_as_written(self, url):
        cut = {"finish_reason": "length", "content": None,
               "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "a.py", "cont'}}]}
        page = get(url, f"/jewels/calls/{chat_record(response=cut)['id']}")[2]
        assert '<span class="pill warn">cut off</span>' in page and "{&quot;path&quot;: &quot;a.py&quot;, &quot;cont</pre>" in page

    def test_a_tool_run_shows_the_call_and_its_result(self, url):
        asked = {"finish_reason": "tool_calls", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]}
        parent = chat_record(response=asked)
        tool = {**records.start("tool", app="jewels", parent=parent["id"]), "seconds": 0.25, "tool_call_id": "c1",
                "approval": "human-allow", "result": "a.txt\n(exit code 0)"}
        records.save(tool)
        page = get(url, f"/jewels/calls/{tool['id']}")[2]
        assert "Approval <b>human-allow</b>" in page
        assert f'Asked for by the model call <a href="/jewels/calls/{parent["id"]}">' in page
        assert "<span class=label>bash</span><pre>{\n  &quot;command&quot;: &quot;ls&quot;\n}</pre>" in page
        assert "<h2>Its result</h2><div class=block><pre>a.txt\n(exit code 0)</pre>" in page

    def test_a_tool_run_whose_call_isnt_on_record(self, url):
        tool = {**records.start("tool", app="jewels"), "seconds": 0.1, "tool_call_id": "c9", "approval": None, "result": None}
        records.save(tool)
        page = get(url, f"/jewels/calls/{tool['id']}")[2]
        assert "Approval <b>not asked</b>" in page and "The call it ran isn't on record" in page and "No result." in page

    def test_a_record_that_isnt_there_or_is_another_apps(self, url, logged):
        assert get(url, "/jewels/calls/chat_2026-11-20T10-00-00_ffffff")[0] == 404
        assert get(url, "/jewels/calls/not-an-id")[0] == 404
        status, _, page = get(url, f"/jewels/calls/{logged[2]['id']}")  # textbot's record, asked for as jewels'
        assert status == 404 and "TimeoutError" not in page


@pytest.fixture
def worked(agents_dir, monkeypatch, tmp_path):
    """A real session of the app "shop", made through the orchestrator with a scripted model:
    turn 1 runs bash then answers; turn 2 answers at once. Returns the conversation."""
    write_agent(agents_dir, "builder", tools=["bash"])
    use_model(monkeypatch, FakeClient([
        reply(tool_calls=[call("bash", {"command": "echo hello"}, id="c1")], reasoning="I should look first."),
        reply("It printed hello.", reasoning="Now I know."),
        reply("Yes, twice."),
    ]))
    conv = orchestrator.new_conversation("builder", app="shop", approver=YES, workspace=tmp_path)
    conv.turn("Say hello\nwith bash")
    conv.turn("Did it work?")
    return conv


class TestSessions:
    def test_an_apps_sessions(self, url, worked):
        status, _, page = get(url, "/shop/sessions")
        assert status == 200 and '<a href="/shop/sessions" class=here>Sessions</a>' in page
        (row,) = page.split("<tr>")[2:]
        assert f'<a href="/shop/sessions/{worked.session.id}">Say hello with bash</a>' in row
        assert "<td class=name>builder</td>" in row and "<td class=num>2</td>" in row and "pill" not in row

    def test_newest_first(self, url, orchestra_dir):
        for session_id in ("2026-11-20T10-00-00_a_1111", "2026-11-22T10-00-00_a_2222", "2026-11-21T10-00-00_a_3333"):
            folder = orchestra_dir / "shop" / "sessions" / session_id
            folder.mkdir(parents=True)
            (folder / "session.json").write_text('{"id": "%s", "agent": "a", "created": "%s"}' % (session_id, session_id[:19]))
        (orchestra_dir / "shop" / "sessions" / "not-a-session").mkdir()
        (orchestra_dir / "shop" / "log").mkdir()  # an app is a folder with a log
        page = get(url, "/shop/sessions")[2]
        assert [row.split("/shop/sessions/")[1][:10] for row in page.split("<tr>")[2:]] == ["2026-11-22", "2026-11-21", "2026-11-20"]
        assert "(no turns)" in page and "not-a-session" not in page

    def test_a_turn_on_claude_shows_its_tool_runs_then_what_it_said(self, url, orchestra_dir):
        # Claude calls orchestra's tools during its one model call: the trace lists them first.
        session = "2026-12-10T10-00-00_reader_1111"
        folder = orchestra_dir / "shop" / "sessions" / session
        folder.mkdir(parents=True)
        (folder / "session.json").write_text(json.dumps({"id": session, "agent": "reader", "created": "2026-12-10T10:00:00"}))
        model = chat_record(app="shop", session=session, request=asking("What does the plan say?"), response={
            "content": "Paint it blue.", "finish_reason": "stop", "tool_calls": [], "ran": [
                {"id": "t1", "tool": "read_file", "ran_by": "orchestra", "input": {"path": "content/plan.md"}, "result": "Step 1: blue.", "failed": False},
                {"id": "t2", "tool": "WebSearch", "ran_by": "claude", "input": {"query": "blue paint"}, "result": "Links: paint.example", "failed": False}]})
        tool = {**records.start("tool", app="shop", session=session, parent=model["id"]), "seconds": 0.01,
                "tool_call_id": "t1", "approval": "auto-allow", "result": "Step 1: blue."}
        records.save(tool)
        (folder / "trace.jsonl").write_text("".join(json.dumps(event) + "\n" for event in [
            {"event": "turn_start", "turn": 1, "task": "What does the plan say?", "time": "2026-12-10T10:00:00"},
            {"event": "tool_run", "step": 1, "record": tool["id"]}, {"event": "model_call", "step": 1, "record": model["id"]},
            {"event": "turn_end", "turn": 1, "outcome": "answered"}]))
        page = get(url, f"/shop/sessions/{session}")[2]
        assert "<span class=label>read_file · auto-allow · " in page and "&quot;path&quot;: &quot;content/plan.md&quot;" in page  # found in the model call's `ran`
        assert "<span class=label>result</span><pre>Step 1: blue.</pre>" in page
        assert page.index("read_file · auto-allow") < page.index("<pre class=words>Paint it blue.</pre>")
        assert "<span class=label>ran by the model itself · WebSearch</span>" in page  # no step of its own, so inside the model's block
        assert "run by orchestra, during the call" not in page  # the tool run is already its own step

    def test_an_app_with_only_calls(self, url, logged):
        assert "No sessions. This app has only made single calls so far." in get(url, "/jewels/sessions")[2]

    def test_one_session_turn_by_turn(self, url, worked):
        status, _, page = get(url, f"/shop/sessions/{worked.session.id}")
        assert status == 200 and f"<h1>{worked.session.id}</h1>" in page
        assert "Agent <b>builder</b>" in page and "Turns <b>2</b>" in page
        one, two = page.split("<h2>Turn ")[1:]
        assert one.startswith("1 </h2>") and "<span class=label>asked</span><pre class=words>Say hello\nwith bash</pre>" in one
        assert "<summary>thinking (20 characters)</summary><pre class=words>I should look first.</pre>" in one
        assert "<span class=label>bash · auto-allow · " in one and "&quot;command&quot;: &quot;echo hello&quot;" in one
        assert "<span class=label>result</span><pre>hello\n\n(exit code 0)</pre>" in one
        assert "<pre class=words>It printed hello.</pre>" in one
        assert one.index("I should look first.") < one.index("echo hello") < one.index("It printed hello.")  # in the order it happened
        assert "Did it work?" in two and "<pre class=words>Yes, twice.</pre>" in two
        assert all(f'<a href="/shop/calls/{record["id"]}"><u>open</u></a>' in page for record in records.read("shop"))

    def test_a_long_result_is_folded_shut(self, url, worked, monkeypatch):
        monkeypatch.setattr(ui.pages, "MAX_RESULT", 5)
        page = get(url, f"/shop/sessions/{worked.session.id}")[2]
        assert "<summary>result (20 characters)</summary><pre>hello\n\n(exit code 0)</pre>" in page

    def test_turns_that_went_wrong(self, url, agents_dir, monkeypatch):
        write_agent(agents_dir, "builder")
        use_model(monkeypatch, FakeClient([RuntimeError("the server fell over")]))
        conv = orchestrator.new_conversation("builder", app="shop")
        with pytest.raises(RuntimeError):
            conv.turn("Try")
        with conv.session.trace_path.open("a") as trace:  # a turn that was killed: it started and never ended
            trace.write('{"event": "turn_start", "time": "2026-11-22T10:00:00.000", "turn": 2, "task": "Again"}\n')
            trace.write('{"event": "model_call", "time": "2026-11-22T10:00:01.000", "step": 1, "record": "chat_2026-11-22T10-00-00_abcdef"}\n')
        page = get(url, f"/shop/sessions/{conv.session.id}")[2]
        assert '<h2>Turn 1 <span class="pill bad">crashed</span></h2>' in page
        assert "The turn crashed</span><pre>RuntimeError: the server fell over</pre>" in page
        assert '<h2>Turn 2 <span class="pill warn">no end</span></h2>' in page
        assert "model_call: its record (chat_2026-11-22T10-00-00_abcdef) isn't in the log." in page
        assert '<span class="pill warn">no end</span>' in get(url, "/shop/sessions")[2]

    def test_a_session_with_no_turns_yet(self, url, agents_dir, monkeypatch):
        write_agent(agents_dir, "builder")
        use_model(monkeypatch, FakeClient([]))
        conv = orchestrator.new_conversation("builder", app="shop")
        (records.app_dir("shop") / "log").mkdir()  # an app is a folder with a log
        assert "No turns yet." in get(url, f"/shop/sessions/{conv.session.id}")[2]

    def test_a_cut_off_step_a_long_task_and_a_symphony(self, url, orchestra_dir):
        session_id = "2026-11-22T10-00-00_a_1111"
        cut = chat_record(app="shop", session=session_id, response={"finish_reason": "length", "content": "It beg"})
        folder = orchestra_dir / "shop" / "sessions" / session_id
        folder.mkdir(parents=True)
        (folder / "session.json").write_text(json.dumps(
            {"id": session_id, "agent": "a", "created": "2026-11-22T10:00:00", "symphony": "project-x"}))
        (folder / "trace.jsonl").write_text(
            json.dumps({"event": "turn_start", "time": "t", "turn": 1, "task": "word " * 100}) + "\n"
            + json.dumps({"event": "model_call", "time": "t", "step": 1, "record": cut["id"]}) + "\n"
            + json.dumps({"event": "turn_end", "time": "t", "turn": 1, "outcome": "max_steps"}) + "\n")
        page = get(url, f"/shop/sessions/{session_id}")[2]
        assert '<a href="/shop/symphonies/project-x">project-x</a> / sessions</p>' in page  # the way back
        assert '<h2>Turn 1 <span class="pill warn">max_steps</span></h2>' in page
        assert '<pre class=words>It beg</pre><span class="pill warn">cut off</span>' in page
        listed = get(url, "/shop/sessions")[2]
        assert "word word" in listed and "…</a>" in listed and "word " * 40 not in listed

    def test_a_session_that_isnt_there(self, url, worked):
        status, _, page = get(url, "/shop/sessions/2026-01-01T00-00-00_builder_0000")
        assert status == 404 and "There&#x27;s no session" in page


@pytest.fixture
def project(agents_dir, monkeypatch, tmp_path):
    """The app "shop" with a symphony "project-x": two agents, content (one file static), two
    links, and one session that wrote a note. Returns (the symphony, the session's conversation)."""
    from orchestra.links import FILE, FOLDER
    from orchestra.symphony import Symphony
    write_agent(agents_dir, "builder", tools=["write_file"])
    write_agent(agents_dir, "planner")
    made = Symphony.create("project-x", app="shop", agents=["planner", "builder"], conductor="# Project X\nRead <the plan> first.\n")
    (made.content_dir / "plan.md").write_text("1. build\n2. test\n")
    (made.static_dir / "rules.md").write_text("no <shortcuts>\n")
    (tmp_path / "code").mkdir()
    (tmp_path / "bug.md").write_text("it breaks\n")
    made.add_link("code", FOLDER, str(tmp_path / "code"), writable=True)
    made.add_link("bug", FILE, str(tmp_path / "bug.md"))
    use_model(monkeypatch, FakeClient([reply(tool_calls=[call("write_file", {"path": "content/notes.md", "content": "done"})]),
                                       reply("Noted.")]))
    conv = orchestrator.new_conversation("builder", app="shop", symphony=made)
    conv.turn("Write a note")
    return made, conv


class TestSymphonies:
    def test_an_apps_symphonies(self, url, project):
        status, _, page = get(url, "/shop/symphonies")
        assert status == 200 and '<a href="/shop/symphonies" class=here>Symphonies</a>' in page
        assert ('<td class=name><a href="/shop/symphonies/project-x">project-x</a></td><td>planner, builder</td>'
                "<td class=num>1</td><td class=num>2</td>") in page  # 1 session, 2 links

    def test_an_app_without_any(self, url, logged):
        assert "No symphonies. An app makes one with Symphony.create()." in get(url, "/jewels/symphonies")[2]

    def test_an_app_with_a_symphony_and_no_calls_yet_is_listed(self, url):
        from orchestra.symphony import Symphony
        Symphony.create("fresh", app="newapp", agents=[], conductor="# Fresh\n")
        assert '<a href="/newapp">newapp</a>' in get(url)[2]
        status, _, page = get(url, "/newapp/symphonies/fresh")
        assert status == 200 and "Agents <b>none</b>" in page and "No sessions yet." in page
        assert "no other files" in page and "<small>none</small>" in page

    def test_one_symphony(self, url, project, tmp_path):
        made, conv = project
        status, _, page = get(url, "/shop/symphonies/project-x")
        assert status == 200 and "<h1>project-x</h1>" in page and "Agents <b>planner, builder</b>" in page
        assert "<span class=label>CONDUCTOR.md</span><pre class=words># Project X\nRead &lt;the plan&gt; first.</pre>" in page
        for path in ("notes.md", "plan.md"):  # notes.md: what the session wrote
            assert f'<li><a href="/shop/symphonies/project-x/content/{path}">{path}</a></li>' in page
        assert '<a href="/shop/symphonies/project-x/content/static/rules.md">static/rules.md</a> <small>read-only</small>' in page
        assert f"<li>code <small>folder, agents can change it</small><br><span class=mono>{(tmp_path / 'code').resolve()}</span></li>" in page
        assert "<li>bug <small>file, read-only</small>" in page
        assert f'<a href="/shop/symphonies/project-x/sessions/{conv.session.id}">Write a note</a>' in page

    def test_its_session_turn_by_turn(self, url, project):
        _, conv = project
        status, _, page = get(url, f"/shop/symphonies/project-x/sessions/{conv.session.id}")
        assert status == 200 and '<a href="/shop/symphonies/project-x">project-x</a> / sessions</p>' in page
        assert "<span class=label>write_file · auto-allow · " in page and "<pre class=words>Noted.</pre>" in page
        assert get(url, "/shop/sessions")[2].count("<tr>") == 0  # a symphony's sessions are listed in the symphony, not here

    def test_a_content_file(self, url, project):
        made, _ = project
        status, _, page = get(url, "/shop/symphonies/project-x/content/static/rules.md")
        assert status == 200 and "<h1>static/rules.md</h1>" in page and "<pre>no &lt;shortcuts&gt;\n</pre>" in page
        (made.content_dir / "empty.md").write_text("")
        assert "The file is empty." in get(url, "/shop/symphonies/project-x/content/empty.md")[2]
        (made.content_dir / "image.bin").write_bytes(b"\xff\xfe\x00\x80")
        assert "This file isn&#x27;t text" not in get(url, "/shop/symphonies/project-x/content/image.bin")[2]
        assert "This file isn't text, so it isn't shown." in get(url, "/shop/symphonies/project-x/content/image.bin")[2]

    def test_a_long_content_file_is_cut(self, url, project, monkeypatch):
        made, _ = project
        monkeypatch.setattr(ui.pages, "MAX_FILE", 4)
        (made.content_dir / "long.md").write_text("abcdefgh")
        page = get(url, "/shop/symphonies/project-x/content/long.md")[2]
        assert "<pre>abcd</pre>" in page and "The first 4 of its 8 characters." in page

    @pytest.mark.parametrize("path", [
        "/shop/symphonies/nothing",                                   # no such symphony
        "/shop/symphonies/..",                                        # not a name a symphony can have
        "/shop/symphonies/project-x/content/missing.md",              # no such file
        "/shop/symphonies/project-x/content/..%2Fsymphony.json",      # outside content/
        "/shop/symphonies/project-x/content/escape.md",               # a shortcut in content/ pointing outside it
        "/shop/symphonies/project-x/sessions/2026-01-01T00-00-00_x_0000",
        "/shop/symphonies/project-x/content",
        "/shop/symphonies/project-x/other/thing",
    ])
    def test_what_isnt_there(self, url, project, path, tmp_path):
        made, _ = project
        (tmp_path / "secret.txt").write_text("TOP SECRET")
        (made.content_dir / "escape.md").symlink_to(tmp_path / "secret.txt")
        status, _, page = get(url, path)
        assert status == 404 and "TOP SECRET" not in page and '"agents"' not in page


class TestRefusals:
    def test_an_app_without_records(self, url, logged):
        status, _, page = get(url, "/nobody")
        assert status == 404 and "There&#x27;s no app called &#x27;nobody&#x27;." in page
        assert '<a href="/jewels">jewels</a>' in page  # still a page you can leave by

    def test_a_page_that_doesnt_exist(self, url, logged):
        status, _, page = get(url, "/jewels/nothing/here")
        assert status == 404 and "There&#x27;s no page at /jewels/nothing/here." in page

    def test_a_damaged_log_is_shown_not_hidden(self, url, logged, orchestra_dir):
        log = orchestra_dir / "jewels" / "log" / "2026-11-21.jsonl"
        log.write_text(log.read_text() + '{"half\n')
        status, _, page = get(url, "/jewels")
        assert status == 500 and "2026-11-21.jsonl:3: not a record" in page

    def test_a_request_addressed_to_another_name(self, url, logged):
        status, _, page = get(url, "/jewels", host="evil.example")
        assert status == 403 and "Describe" not in page
        assert get(url, "/jewels", host="localhost:8002")[0] == 200
        assert get(url, "/health", host="evil.example")[0] == 200  # says nothing about what's held


def test_a_sessions_page_shows_notes_added_between_turns():
    from orchestra.interfaces import pages
    turn = {"turn": 1, "task": "hi", "started": "2026-12-15T08:00:00", "outcome": "answered", "error": None, "steps": [],
            "notes": [{"time": "2026-12-16T08:00:01.000", "text": "Sent Wed 8:00 AM: gym"}]}
    meta = {"id": "s1", "agent": "helper", "created": "2026-12-15T08:00:00", "symphony": None}
    html = pages.session("remind", ["remind"], meta, [turn], {})
    assert "note · 2026-12-16 08:00" in html and "Sent Wed 8:00 AM: gym" in html
