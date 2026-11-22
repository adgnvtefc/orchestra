"""links.py: the kinds of things a symphony can link to, and how each is read."""

import pytest

from orchestra.links import BUILTIN_LINK_KINDS, FILE, FOLDER, LinkKind, available_link_kinds
from orchestra.tools.base import MAX_OUTPUT_CHARS


class TestFolder:
    def test_check_stores_the_real_path(self, tmp_path, monkeypatch):
        (tmp_path / "project").mkdir()
        monkeypatch.chdir(tmp_path)
        assert FOLDER.check("project") == str((tmp_path / "project").resolve())
        assert FOLDER.folder is True

    @pytest.mark.parametrize("make", ["nothing", "file"])
    def test_check_refuses_what_isnt_a_folder(self, tmp_path, make):
        target = tmp_path / "x"
        if make == "file":
            target.write_text("a file")
        with pytest.raises(ValueError, match="isn't a folder"):
            FOLDER.check(str(target))

    def test_read_lists_it(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "README.md").write_text("hi")
        assert FOLDER.read(str(tmp_path)) == "README.md\nsrc/"

    def test_read_an_empty_or_vanished_folder(self, tmp_path):
        assert "is empty" in FOLDER.read(str(tmp_path))
        assert "isn't there any more" in FOLDER.read(str(tmp_path / "gone"))


class TestFile:
    def test_check_and_read(self, tmp_path):
        (tmp_path / "notes.md").write_text("the notes")
        stored = FILE.check(str(tmp_path / "notes.md"))
        assert FILE.read(stored) == "the notes" and FILE.folder is False

    def test_check_refuses_a_folder(self, tmp_path):
        with pytest.raises(ValueError, match="isn't a file"):
            FILE.check(str(tmp_path))

    @pytest.mark.parametrize("content, says", [("", "is empty"), (b"\xff\xfe\x00", "is binary")])
    def test_read_what_cant_be_shown(self, tmp_path, content, says):
        path = tmp_path / "f"
        path.write_bytes(content.encode() if isinstance(content, str) else content)
        assert says in FILE.read(str(path))

    def test_read_a_vanished_file(self, tmp_path):
        assert "isn't there any more" in FILE.read(str(tmp_path / "gone.md"))

    def test_long_files_are_cut(self, tmp_path):
        (tmp_path / "big.txt").write_text("x" * (MAX_OUTPUT_CHARS * 2))
        assert len(FILE.read(str(tmp_path / "big.txt"))) < MAX_OUTPUT_CHARS * 2


class TestAvailable:
    THREAD = LinkKind("thread", check=lambda target: target, read=lambda target: f"messages of {target}")

    def test_built_ins_plus_an_apps_own(self):
        kinds = available_link_kinds([self.THREAD])
        assert list(kinds) == ["folder", "file", "thread"]
        assert kinds["thread"].read("c1") == "messages of c1"
        assert set(available_link_kinds()) == {k.name for k in BUILTIN_LINK_KINDS}

    def test_a_name_used_twice_is_an_error(self):
        with pytest.raises(ValueError, match="two link kinds are named 'folder'"):
            available_link_kinds([LinkKind("folder", check=str, read=str)])
