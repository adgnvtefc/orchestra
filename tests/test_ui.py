"""interfaces/ui.py and pages.py: the show-only web page. Each test runs a real UI server on a
free port over a temp ~/.orchestra, and reads its pages over HTTP."""

import threading
import urllib.error
import urllib.request

import pytest

from orchestra import records
from orchestra.interfaces import ui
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
                     "Session <b>s1</b>", "Symphony <b>project-x</b>"):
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


class TestRefusals:
    def test_an_app_without_records(self, url, logged):
        status, _, page = get(url, "/nobody")
        assert status == 404 and "There&#x27;s no app called &#x27;nobody&#x27; with records." in page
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
