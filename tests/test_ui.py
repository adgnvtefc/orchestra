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
        assert "Describe a paper moon" in rows[1] and "<td class=num>1,234</td><td class=num>512</td>" in rows[1]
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
