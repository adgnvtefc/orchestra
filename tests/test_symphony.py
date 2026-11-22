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
