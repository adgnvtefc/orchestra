"""Records: the envelope every record has, checking the caller's input, and where records go."""

import json
import re
import threading

import pytest

from orchestra import provenance, records


def read_log(orchestra_dir, app):
    """Every record saved for `app`, oldest first."""
    lines = []
    for path in sorted((orchestra_dir / app / "log").glob("*.jsonl")):
        lines += path.read_text().splitlines()
    return [json.loads(line) for line in lines]


class TestStart:
    def test_envelope(self):
        record = records.start("chat", app="jewels", metadata={"job": "3f2a"}, parent="tool_x", session="s1")
        assert record["v"] == records.FORMAT_VERSION
        assert re.fullmatch(r"chat_\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d_[0-9a-f]{6}", record["id"])
        assert (record["app"], record["kind"], record["parent"], record["session"]) == ("jewels", "chat", "tool_x", "s1")
        assert record["metadata"] == {"job": "3f2a"}
        assert (record["seconds"], record["error"]) == (None, None)  # filled in when the work ends
        assert record["orchestra"] == provenance.orchestra_version()

    def test_symphony(self):
        assert records.start("chat", app="textbot")["symphony"] is None
        assert records.start("chat", app="textbot", symphony="contact-a")["symphony"] == "contact-a"
        with pytest.raises(ValueError, match="symphony name must be a plain name"):
            records.start("chat", app="textbot", symphony="../x")

    def test_version_2_is_the_one_with_symphony(self):
        assert records.FORMAT_VERSION == 2

    def test_id_says_its_day(self):
        record = records.start("chat", app="jewels")
        assert record["id"].split("_")[1][:10] == record["time"][:10]

    def test_defaults(self):
        record = records.start("chat", app="jewels")
        assert (record["metadata"], record["parent"], record["session"]) == ({}, None, None)

    def test_ids_are_unique(self):
        assert len({records.start("chat", app="a")["id"] for _ in range(200)}) == 200

    @pytest.mark.parametrize("app", ["jewels", "orchestra", "my_app.v2", "A1"])
    def test_plain_app_names(self, app):
        assert records.start("chat", app=app)["app"] == app

    @pytest.mark.parametrize("app", ["", "../escape", "a/b", ".hidden", "-x", "has space", None, 3])
    def test_app_names_that_cant_be_folders(self, app):
        with pytest.raises(ValueError, match="app must be a plain name"):
            records.start("chat", app=app)

    def test_sessions_is_not_an_app_name(self):
        # ~/.orchestra/sessions/ holds sessions from before apps
        with pytest.raises(ValueError, match="can't be called 'sessions'"):
            records.start("chat", app="sessions")

    def test_app_dir(self, orchestra_dir):
        assert records.app_dir("jewels") == orchestra_dir / "jewels"
        with pytest.raises(ValueError):
            records.app_dir("../escape")

    @pytest.mark.parametrize("metadata", [["job"], "job=1"])
    def test_metadata_must_be_a_dict(self, metadata):
        with pytest.raises(ValueError, match="metadata must be a dict"):
            records.start("chat", app="jewels", metadata=metadata)

    @pytest.mark.parametrize("metadata", [{"when": object()}, {"tags": {1, 2}}])
    def test_metadata_must_be_storable(self, metadata):
        # checked up front: better to fail now than after the model's time is spent
        with pytest.raises(ValueError, match="storable as JSON"):
            records.start("chat", app="jewels", metadata=metadata)


class TestSave:
    def test_goes_to_the_apps_log_for_its_day(self, orchestra_dir):
        record = records.start("chat", app="jewels")
        path = records.save(record)
        assert path == orchestra_dir / "jewels" / "log" / f"{record['time'][:10]}.jsonl"
        assert read_log(orchestra_dir, "jewels") == [record]

    def test_appends(self, orchestra_dir):
        first, second = records.start("chat", app="jewels"), records.start("chat", app="jewels")
        records.save(first)
        records.save(second)
        assert [r["id"] for r in read_log(orchestra_dir, "jewels")] == [first["id"], second["id"]]

    def test_apps_are_kept_apart(self, orchestra_dir):
        records.save(records.start("chat", app="jewels"))
        records.save(records.start("chat", app="chaos"))
        assert len(read_log(orchestra_dir, "jewels")) == len(read_log(orchestra_dir, "chaos")) == 1

    def test_anything_unencodable_is_written_as_text(self, orchestra_dir):
        record = records.start("chat", app="jewels")
        record["response"] = {"odd": object()}
        records.save(record)
        assert read_log(orchestra_dir, "jewels")[0]["response"]["odd"].startswith("<object object")

    def test_threads_never_interleave_lines(self, orchestra_dir):
        # Guards the result, not the lock: on macOS this passes even without records' lock,
        # because the OS appends each write whole. The lock is for when Python splits a write.
        def save_many():
            for _ in range(20):
                record = records.start("chat", app="jewels")
                record["response"] = "x" * 50_000  # long lines are the ones that could interleave
                records.save(record)

        threads = [threading.Thread(target=save_many) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(read_log(orchestra_dir, "jewels")) == 160  # every line parses as one whole record


def chat_record(app="jewels", time="2026-11-20T10:00:00.000", **fields):
    """A saved chat record, as chat() would write it (only the fields reading looks at)."""
    record = {**records.start("chat", app=app), "time": time, "seconds": 2.0,
              "request": {"model": "m", "messages": []},
              "response": {"finish_reason": "stop"}, "usage": {"prompt": 10, "completion": 5, "cached": 4}}
    record["id"] = f"chat_{time[:10]}T{time[11:19].replace(':', '-')}_{record['id'][-6:]}"
    record.update(fields)
    records.save(record)
    return record


class TestReading:
    def test_apps_are_the_folders_with_a_log(self, orchestra_dir):
        assert records.apps() == []  # no ~/.orchestra at all yet
        chat_record(app="jewels")
        chat_record(app="better-pixels")
        (orchestra_dir / "sessions").mkdir()  # sessions from before apps: no log, not an app
        assert records.apps() == ["better-pixels", "jewels"]

    def test_read_is_oldest_first_across_days(self):
        late = chat_record(time="2026-11-21T09:00:00.000")
        early = chat_record(time="2026-11-20T09:00:00.000")
        same_day = chat_record(time="2026-11-21T10:00:00.000")
        assert [r["id"] for r in records.read("jewels")] == [early["id"], late["id"], same_day["id"]]

    def test_a_damaged_line_says_where(self, orchestra_dir):
        chat_record()
        log = orchestra_dir / "jewels" / "log" / "2026-11-20.jsonl"
        log.write_text(log.read_text() + '{"half a rec\n')
        with pytest.raises(ValueError, match=r"2026-11-20.jsonl:2: not a record"):
            list(records.read("jewels"))

    def test_find_by_id_in_any_app(self):
        chat_record(app="jewels")
        wanted = chat_record(app="better-pixels", time="2026-11-20T11:00:00.000")
        assert records.find(wanted["id"]) == wanted

    @pytest.mark.parametrize("record_id", ["chat_2026-11-20T10-00-00_aaaaaa", "not-an-id", "chat_2026-11-19T10-00-00_abc"])
    def test_find_nothing(self, record_id):
        chat_record()
        assert records.find(record_id) is None


class TestSummarize:
    def test_totals(self):
        recs = [
            chat_record(time="2026-11-20T10:00:00.000"),
            chat_record(time="2026-11-21T10:00:00.000", response={"finish_reason": "length"}),
            chat_record(time="2026-11-19T10:00:00.000", error="TimeoutError: x", response=None, usage=None, seconds=600.0),
            {**records.start("tool", app="jewels"), "time": "2026-11-20T10:00:01.000", "seconds": 0.5},
        ]
        assert records.summarize(recs) == {
            "chats": 3, "tools": 1, "errors": 1, "cut_off": 1,
            "tokens": {"prompt": 20, "completion": 10, "cached": 8},
            "seconds": 604.5, "first": "2026-11-19T10:00:00.000", "last": "2026-11-21T10:00:00.000",
        }

    def test_nothing(self):
        assert records.summarize([]) == {"chats": 0, "tools": 0, "errors": 0, "cut_off": 0,
                                         "tokens": {"prompt": 0, "completion": 0, "cached": 0},
                                         "seconds": 0.0, "first": None, "last": None}


class TestSaveWrites:
    def test_a_new_log_is_owner_only(self, orchestra_dir):
        path = records.save(records.start("chat", app="jewels"))
        assert path.stat().st_mode & 0o777 == 0o600

    def test_each_record_is_one_line_even_if_the_os_writes_it_in_pieces(self, orchestra_dir, monkeypatch):
        import os
        real = os.write
        monkeypatch.setattr(records.os, "write", lambda fd, data: real(fd, data[:7]))  # 7 bytes at a time
        record = {**records.start("chat", app="jewels"), "request": {"messages": ["x" * 100]}}
        records.save(record)
        assert list(records.read("jewels")) == [json.loads(json.dumps(record))]


class TestAskedAndOutcome:
    def test_asked_is_the_last_user_message(self):
        record = chat_record(request={"model": "m", "messages": [
            {"role": "user", "content": "first"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "second"},
            {"role": "assistant", "content": None, "tool_calls": []}, {"role": "tool", "content": "result"}]})
        assert records.asked(record) == "second"

    def test_asked_reads_the_parts_form_and_copes_with_none(self):
        parts = [{"type": "text", "text": "what is"}, {"type": "image_url", "image_url": {}}, {"type": "text", "text": "this?"}]
        assert records.asked(chat_record(request={"model": "m", "messages": [{"role": "user", "content": parts}]})) == "what is  this?"
        assert records.asked(chat_record(request={"model": "m", "messages": [{"role": "user", "content": None}]})) == ""
        assert records.asked(chat_record()) == ""  # no user message at all

    def test_outcome(self):
        assert records.outcome(chat_record()) == "ok"
        assert records.outcome(chat_record(response={"finish_reason": "length"})) == "cut off"
        assert records.outcome(chat_record(error="TimeoutError: slow", response=None)) == "error"
        tool = {**records.start("tool", app="jewels"), "seconds": 0.1}
        assert records.outcome(tool) == "ok"

    def test_tool_call_is_found_in_the_parent(self):
        parent = chat_record(response={"finish_reason": "tool_calls", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}},
            {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]})
        tool = {**records.start("tool", app="jewels", parent=parent["id"]), "tool_call_id": "c2"}
        assert records.tool_call(tool, parent) == {"name": "read_file", "arguments": '{"path": "a"}'}
        assert records.tool_call({**tool, "tool_call_id": "c9"}, parent) is None
        assert records.tool_call(tool, None) is None
        assert records.tool_call(tool, chat_record(error="x", response=None)) is None

    def test_tool_call_is_found_among_what_ran_during_a_claude_call(self):
        # Claude calls its tools during the model call: the parent lists them in `ran`, not tool_calls.
        parent = chat_record(response={"finish_reason": "stop", "tool_calls": [], "ran": [
            {"id": "t1", "tool": "WebSearch", "ran_by": "claude", "input": {"query": "x"}, "result": "y", "failed": False},
            {"id": "t2", "tool": "read_file", "ran_by": "orchestra", "input": {"path": "a"}, "result": "A", "failed": False}]})
        tool = {**records.start("tool", app="jewels", parent=parent["id"]), "tool_call_id": "t2"}
        assert records.tool_call(tool, parent) == {"name": "read_file", "arguments": '{"path": "a"}'}
        assert records.tool_call({**tool, "tool_call_id": "t9"}, parent) is None


PHOTO = "data:image/jpeg;base64," + "A" * 65536  # 65,536 base64 characters are 49,152 bytes: 48 KB


class TestWithoutImages:
    def test_an_image_sent_as_data_becomes_a_line_saying_what_it_was(self):
        messages = [{"role": "system", "content": "Describe photos."},
                    {"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                                 {"type": "image_url", "image_url": {"url": PHOTO, "detail": "low"}}]}]
        cleaned = records.without_images(messages)
        assert cleaned[0] is messages[0]  # a message without an image is passed through as it is
        assert cleaned[1]["content"] == [{"type": "text", "text": "What is this?"},
                                         {"type": "image_url", "image_url": {"url": "[image/jpeg, 48 KB, not kept]", "detail": "low"}}]
        assert messages[1]["content"][1]["image_url"]["url"] == PHOTO  # what was given is untouched

    def test_a_link_to_an_image_stays(self):
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}]}]
        assert records.without_images(messages) == messages

    @pytest.mark.parametrize("url, line", [
        ("data:image/png;base64,AAAA", "[image/png, 1 KB, not shown]"),        # tiny: never "0 KB"
        ("data:image/svg+xml,<svg>" + "x" * 2043 + "</svg>", "[image/svg+xml, 2 KB, not shown]"),  # not base64: its length
        ("data:;base64," + "A" * 4096, "[data, 3 KB, not shown]"),            # no type given
    ])
    def test_the_line(self, url, line):
        (message,) = records.without_images([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}], "not shown")
        assert message["content"][0]["image_url"]["url"] == line

    def test_content_that_isnt_parts_or_isnt_well_formed_is_left_alone(self):
        messages = [{"role": "user", "content": "data:image/png;base64,AAAA"}, {"role": "assistant", "content": None},
                    {"role": "user", "content": ["text", {"type": "image_url", "image_url": "data:image/png;base64,AAAA"},
                                                 {"type": "image_url", "image_url": {"url": None}}, {"type": "text", "text": "hi"}]}]
        assert records.without_images(messages) == messages
