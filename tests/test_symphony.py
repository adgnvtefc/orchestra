"""symphony.py: a symphony's folder, symphony.json, and its content with CONDUCTOR.md."""

import json

import pytest

from orchestra.symphony import CONDUCTOR, Symphony, list_symphonies, symphonies_dir

GUIDE = "# Contact A\nNotes about this person are in notes.md.\n"


def make(name="contact-a", app="textbot", agents=("texting",), conductor=GUIDE):
    return Symphony.create(name, app=app, agents=list(agents), conductor=conductor)


class TestCreate:
    def test_the_folder(self, orchestra_dir):
        symphony = make()
        assert symphony.folder == orchestra_dir / "textbot" / "symphonies" / "contact-a"
        assert sorted(p.name for p in symphony.folder.iterdir()) == ["content", "symphony.json"]
        assert symphony.static_dir == symphony.content_dir / "static" and symphony.static_dir.is_dir()
        assert (symphony.content_dir / CONDUCTOR).read_text() == GUIDE

    def test_symphony_json(self):
        symphony = make()
        meta = json.loads((symphony.folder / "symphony.json").read_text())
        assert {k: meta[k] for k in ("name", "app", "agents")} == {"name": "contact-a", "app": "textbot", "agents": ["texting"]}
        assert meta["created"]
        assert (symphony.name, symphony.app, symphony.agents) == ("contact-a", "textbot", ["texting"])

    def test_never_overwrites_one_that_exists(self):
        make()
        with pytest.raises(FileExistsError):
            make(conductor="something else")
        assert Symphony.open("contact-a", app="textbot").conductor == GUIDE

    @pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "-x", 7])
    def test_a_bad_name_writes_nothing(self, orchestra_dir, name):
        with pytest.raises(ValueError, match="symphony name must be a plain name"):
            make(name=name)
        assert not orchestra_dir.exists()

    def test_a_bad_app_or_agent_writes_nothing(self, orchestra_dir):
        with pytest.raises(ValueError, match="app must be"):
            make(app="../x")
        with pytest.raises(ValueError, match="agent must be"):
            make(agents=["planner", "a/b"])
        assert not orchestra_dir.exists()

    def test_the_same_name_in_two_apps_is_two_symphonies(self):
        assert make(app="textbot").folder != make(app="tutor").folder


class TestAgents:
    def test_any_number(self):
        night = make("night-1", app="chaos", agents=("planner", "builder", "reviewer"))
        assert night.agents == ["planner", "builder", "reviewer"]
        assert make("archive", agents=()).agents == []  # content only, for now

    def test_repeats_are_dropped_in_order(self):
        assert make(agents=("builder", "planner", "builder")).agents == ["builder", "planner"]

    def test_a_bare_string_is_refused(self, orchestra_dir):
        with pytest.raises(ValueError, match="agents must be a list"):
            Symphony.create("contact-a", app="textbot", agents="texting", conductor=GUIDE)
        assert not orchestra_dir.exists()

    def test_more_can_be_added_later_and_are_kept(self):
        make(agents=("texting",)).add_agent("summarizer")
        symphony = Symphony.open("contact-a", app="textbot")
        symphony.add_agent("summarizer")  # already there: nothing changes
        assert Symphony.open("contact-a", app="textbot").agents == ["texting", "summarizer"]
        assert not list(symphony.folder.glob("*.tmp"))

    def test_an_added_name_is_checked(self):
        symphony = make()
        with pytest.raises(ValueError, match="agent must be"):
            symphony.add_agent("../x")
        assert symphony.agents == ["texting"]

    def test_the_list_cant_be_changed_from_outside(self):
        symphony = make()
        symphony.agents.append("sneaky")
        assert symphony.agents == ["texting"]


class TestOpen:
    def test_what_create_made(self):
        made = make()
        opened = Symphony.open("contact-a", app="textbot")
        assert (opened.folder, opened.meta) == (made.folder, made.meta)

    def test_a_missing_one_lists_the_ones_there_are(self):
        make("contact-a")
        make("contact-b")
        with pytest.raises(FileNotFoundError, match=r"no symphony 'contact-c' for app 'textbot' \(its symphonies: contact-a, contact-b\)"):
            Symphony.open("contact-c", app="textbot")

    def test_none_at_all(self):
        with pytest.raises(FileNotFoundError, match="its symphonies: none"):
            Symphony.open("contact-a", app="textbot")

    def test_a_name_is_never_a_path(self):
        with pytest.raises(ValueError):
            Symphony.open("../../etc", app="textbot")


class TestContent:
    def test_conductor_is_read_fresh(self):
        # agents keep it current (R20), so a symphony object never caches it
        symphony = make()
        (symphony.content_dir / CONDUCTOR).write_text("# Contact A\nUpdated.\n")
        assert symphony.conductor == "# Contact A\nUpdated.\n"

    def test_the_app_can_add_its_own_files(self):
        symphony = make()
        (symphony.content_dir / "notes.md").write_text("- allergic to peanuts\n")
        assert (Symphony.open("contact-a", app="textbot").content_dir / "notes.md").read_text() == "- allergic to peanuts\n"


class TestList:
    def test_sorted_and_only_real_symphonies(self, orchestra_dir):
        assert list_symphonies("textbot") == []
        make("contact-b")
        make("contact-a")
        (symphonies_dir("textbot") / "half-made").mkdir()  # no symphony.json: not a symphony
        assert list_symphonies("textbot") == ["contact-a", "contact-b"]


class TestOverview:
    """What every session in a symphony starts with (R21)."""

    def test_conductor_in_full_then_the_lists(self):
        symphony = make()
        text = symphony.overview()
        assert "## The symphony 'contact-a'" in text
        assert "keep CONDUCTOR.md current" in text  # agents keep the guide up to date (R20)
        assert "### CONDUCTOR.md\n# Contact A\nNotes about this person are in notes.md.\n\n" in text
        assert text.endswith("### Its other files (in content/)\n(none yet)\n\n"
                             "### Its past sessions (oldest first)\n(none yet)")
        assert "### Its folders\n" in text
        for name in ("content/", "static/", "sessions/", "scratch/"):
            assert f"- {name}: " in text
        assert 'runs in a folder that holds these folders, so the same paths work in a command\n("cat content/plan.md")' in text
        assert "each folder's full path is also in a variable named after it ($CONTENT, $STATIC, $SESSIONS, $SCRATCH)." in text

    def test_lists_files_but_doesnt_open_them(self):
        symphony = make()
        (symphony.content_dir / "notes.md").write_text("SECRET-CONTENTS")
        (symphony.content_dir / "plans").mkdir()
        (symphony.content_dir / "plans" / "march.md").write_text("x")
        text = symphony.overview()
        assert "- notes.md\n- plans/march.md" in text
        assert "SECRET-CONTENTS" not in text
        assert "- CONDUCTOR.md" not in text  # it's shown in full above, not listed again

    def test_lists_past_sessions_oldest_first(self):
        symphony = make()
        symphony.sessions_dir.mkdir()
        for session_id in ("2026-11-22T09-00-00_texting_bbbb", "2026-11-21T09-00-00_texting_aaaa"):
            (symphony.sessions_dir / session_id).mkdir()
        assert ("- 2026-11-21T09-00-00_texting_aaaa (agent texting, started 2026-11-21 09:00)\n"
                "- 2026-11-22T09-00-00_texting_bbbb (agent texting, started 2026-11-22 09:00)") in symphony.overview()

    def test_reads_conductor_fresh(self):
        symphony = make()
        (symphony.content_dir / CONDUCTOR).write_text("# Contact A\nNow with a phone number file.\n")
        assert "Now with a phone number file." in symphony.overview()

    def test_long_lists_are_cut(self, monkeypatch):
        from orchestra import symphony as module
        monkeypatch.setattr(module, "MAX_LISTED_FILES", 2)
        monkeypatch.setattr(module, "MAX_LISTED_SESSIONS", 2)
        symphony = make()
        for name in ("a.md", "b.md", "c.md"):
            (symphony.content_dir / name).write_text("x")
        symphony.sessions_dir.mkdir()
        for day in ("19", "20", "21", "22"):
            (symphony.sessions_dir / f"2026-11-{day}T09-00-00_texting_aaaa").mkdir()
        text = symphony.overview()
        assert "- a.md\n- b.md\n(1 file not listed)" in text  # the first files
        assert ("(2 earlier sessions not listed)\n- 2026-11-21T09-00-00_texting_aaaa (agent texting, started 2026-11-21 09:00)\n"
                "- 2026-11-22T09-00-00_texting_aaaa (agent texting, started 2026-11-22 09:00)") in text  # the most recent


    def test_a_folder_that_isnt_a_session_id_is_listed_as_it_is(self):
        symphony = make()
        symphony.sessions_dir.mkdir()
        (symphony.sessions_dir / "copied-by-hand").mkdir()
        assert "- copied-by-hand\n" in symphony.overview() + "\n"


class TestFolders:
    def test_one_path_for_each_of_the_folders(self, tmp_path):
        from orchestra.symphony import FOLDERS
        symphony = make()
        paths = symphony.folder_paths(scratch=tmp_path)
        assert list(paths) == [name for name, _, _ in FOLDERS]
        assert paths == {"content": symphony.content_dir, "static": symphony.static_dir,
                         "sessions": symphony.sessions_dir, "scratch": tmp_path}

    def test_only_content_and_scratch_are_writable(self):
        from orchestra.symphony import FOLDERS
        assert {name for name, writable, _ in FOLDERS if writable} == {"content", "scratch"}


class TestLinks:
    """A symphony's links to things outside orchestra (R18): stored, checked, listed."""

    def test_none_at_first(self):
        assert make().links == []

    def test_added_links_are_stored_in_order(self, tmp_path):
        from orchestra.links import FILE, FOLDER
        (tmp_path / "jewels").mkdir()
        (tmp_path / "notes.md").write_text("n")
        symphony = make()
        symphony.add_link("jewels", FOLDER, str(tmp_path / "jewels"), writable=True)
        symphony.add_link("notes", FILE, str(tmp_path / "notes.md"))
        assert Symphony.open("contact-a", app="textbot").links == [
            {"name": "jewels", "kind": "folder", "target": str((tmp_path / "jewels").resolve()), "writable": True},
            {"name": "notes", "kind": "file", "target": str((tmp_path / "notes.md").resolve()), "writable": False}]

    def test_an_apps_own_kind(self):
        from orchestra.links import LinkKind
        thread = LinkKind("imessage", check=lambda target: target.strip(), read=lambda target: "")
        symphony = make()
        symphony.add_link("thread", thread, " chat-42 ")
        assert symphony.links == [{"name": "thread", "kind": "imessage", "target": "chat-42", "writable": False}]

    @pytest.mark.parametrize("name, error", [
        ("content", "already a folder or link"), ("scratch", "already a folder or link"), ("../x", "link name must be"),
        ("jewels", "already a folder or link"), ("Jewels", "share its shell variable $JEWELS"),
    ])
    def test_a_name_that_would_clash_is_refused(self, tmp_path, name, error):
        from orchestra.links import FOLDER
        symphony = make()
        symphony.add_link("jewels", FOLDER, str(tmp_path))
        with pytest.raises(ValueError, match=error.replace("$", r"\$")):
            symphony.add_link(name, FOLDER, str(tmp_path))
        assert len(Symphony.open("contact-a", app="textbot").links) == 1

    def test_a_bad_target_is_refused_before_saving(self, tmp_path):
        from orchestra.links import FOLDER
        symphony = make()
        with pytest.raises(ValueError, match="isn't a folder"):
            symphony.add_link("gone", FOLDER, str(tmp_path / "nope"))
        assert Symphony.open("contact-a", app="textbot").links == []

    def test_only_a_folder_link_can_be_writable(self, tmp_path):
        from orchestra.links import FILE
        (tmp_path / "f.md").write_text("x")
        with pytest.raises(ValueError, match="only a folder link can be writable"):
            make().add_link("f", FILE, str(tmp_path / "f.md"), writable=True)

    def test_the_overview_lists_them(self, tmp_path):
        from orchestra.links import FILE, FOLDER
        (tmp_path / "notes.md").write_text("n")
        symphony = make()
        symphony.add_link("jewels", FOLDER, str(tmp_path), writable=True)
        symphony.add_link("notes", FILE, str(tmp_path / "notes.md"))
        text = symphony.overview()
        assert f"- jewels: folder {tmp_path.resolve()} (read and change)" in text
        assert f"- notes: file {(tmp_path / 'notes.md').resolve()} (read only)" in text

    def test_a_symphony_from_before_links_has_none(self):
        symphony = make()
        del symphony.meta["links"]
        assert symphony.links == [] and "### Its links" in symphony.overview()


class TestFilesAndApps:
    def test_files_are_the_content_other_than_the_guide(self, tmp_path):
        from orchestra.symphony import Symphony, apps
        assert apps() == []
        symphony = Symphony.create("project-x", app="shop", agents=["a"], conductor="# X\n")
        (symphony.content_dir / "plan.md").write_text("p")
        (symphony.static_dir / "rules.md").write_text("r")
        assert symphony.files() == ["plan.md", "static/rules.md"]
        assert symphony.content_file("static/rules.md").read_text() == "r"
        assert symphony.created == symphony.meta["created"]
        assert apps() == ["shop"]

    @pytest.mark.parametrize("path", ["missing.md", "../symphony.json", "static", "escape.md", "/etc/hosts"])
    def test_a_content_file_must_be_a_file_inside_content(self, tmp_path, path):
        from orchestra.symphony import Symphony
        symphony = Symphony.create("project-x", app="shop", agents=["a"], conductor="# X\n")
        (tmp_path / "secret.txt").write_text("s")
        (symphony.content_dir / "escape.md").symlink_to(tmp_path / "secret.txt")
        with pytest.raises(FileNotFoundError, match="has no content file"):
            symphony.content_file(path)
