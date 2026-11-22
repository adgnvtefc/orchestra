"""Filesystem tools: read_file, write_file, and the workspace boundary they share.

The `workspace` fixture (conftest.py, autouse) points every test at a temp directory.
"""

import os

import pytest

from orchestra.tools.base import MAX_OUTPUT_CHARS
from orchestra.tools.builtin.fs import _resolve, read_file, write_file

# Paths a model might send, that must never reach outside the workspace.
ESCAPES = [
    "..",
    "../secret.txt",
    "../../etc/passwd",
    "/etc/passwd",
    "sub/../../secret.txt",
    "./../secret.txt",
    "sub/./../../secret.txt",
]


class TestResolve:
    @pytest.mark.parametrize("path", ["a.txt", "sub/a.txt", "./a.txt", "sub/../a.txt", "a/b/c/d.txt"])
    def test_paths_inside_are_allowed(self, ctx, workspace, path):
        assert _resolve(ctx, path).is_relative_to(workspace)

    def test_workspace_itself_is_allowed(self, ctx, workspace):
        assert _resolve(ctx, ".") == workspace

    @pytest.mark.parametrize("path", ESCAPES)
    def test_paths_outside_are_blocked(self, ctx, path):
        with pytest.raises(PermissionError, match="outside the workspace"):
            _resolve(ctx, path)

    def test_symlink_pointing_outside_is_blocked(self, ctx, workspace, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret")
        (workspace / "link").symlink_to(outside)
        with pytest.raises(PermissionError):
            _resolve(ctx, "link/secret.txt")

    def test_symlink_pointing_inside_is_allowed(self, ctx, workspace):
        (workspace / "real").mkdir()
        (workspace / "alias").symlink_to(workspace / "real")
        assert _resolve(ctx, "alias/x.txt") == workspace / "real" / "x.txt"

    def test_prefix_sibling_directory_is_blocked(self, ctx, workspace):
        # "workspace_evil" starts with the string "workspace"; a naive startswith() check would allow it.
        (workspace.parent / "workspace_evil").mkdir()
        with pytest.raises(PermissionError):
            _resolve(ctx, "../workspace_evil/x.txt")


class TestReadFile:
    def test_reads_text(self, ctx, workspace):
        (workspace / "a.txt").write_text("hello\nworld")
        assert read_file(ctx, "a.txt") == "hello\nworld"

    def test_reads_nested(self, ctx, workspace):
        (workspace / "sub").mkdir()
        (workspace / "sub" / "a.txt").write_text("nested")
        assert read_file(ctx, "sub/a.txt") == "nested"

    def test_unicode(self, ctx, workspace):
        (workspace / "u.txt").write_text("héllo ✓ 日本")
        assert read_file(ctx, "u.txt") == "héllo ✓ 日本"

    def test_empty_file_says_so(self, ctx, workspace):
        (workspace / "empty.txt").write_text("")
        assert read_file(ctx, "empty.txt") == "empty.txt is empty."

    def test_binary_file_says_so(self, ctx, workspace):
        (workspace / "img.bin").write_bytes(bytes(range(256)))
        assert read_file(ctx, "img.bin") == "img.bin is a binary file and can't be shown as text."

    def test_long_file_is_truncated(self, ctx, workspace):
        (workspace / "big.txt").write_text("x" * (MAX_OUTPUT_CHARS * 2))
        assert "characters omitted" in read_file(ctx, "big.txt")

    def test_missing_file_raises(self, ctx):
        with pytest.raises(FileNotFoundError):
            read_file(ctx, "nope.txt")

    def test_directory_raises(self, ctx, workspace):
        (workspace / "sub").mkdir()
        with pytest.raises(IsADirectoryError):
            read_file(ctx, "sub")

    @pytest.mark.parametrize("path", ESCAPES)
    def test_cannot_read_outside(self, ctx, path):
        with pytest.raises(PermissionError):
            read_file(ctx, path)

    def test_cannot_read_real_file_outside(self, ctx, workspace):
        # Not just "the path looks bad": a real file next to the workspace stays unreadable.
        (workspace.parent / "secret.txt").write_text("TOP SECRET")
        with pytest.raises(PermissionError):
            read_file(ctx, "../secret.txt")


class TestWriteFile:
    def test_writes_and_confirms(self, ctx, workspace):
        assert write_file(ctx, "a.txt", "hello") == "Wrote 5 characters to a.txt."
        assert (workspace / "a.txt").read_text() == "hello"

    def test_creates_parent_dirs(self, ctx, workspace):
        write_file(ctx, "a/b/c.txt", "deep")
        assert (workspace / "a" / "b" / "c.txt").read_text() == "deep"

    def test_overwrites_existing(self, ctx, workspace):
        (workspace / "a.txt").write_text("old content that is longer")
        write_file(ctx, "a.txt", "new")
        assert (workspace / "a.txt").read_text() == "new"

    def test_empty_content(self, ctx, workspace):
        assert write_file(ctx, "e.txt", "") == "Wrote 0 characters to e.txt."
        assert (workspace / "e.txt").read_text() == ""

    def test_special_characters_round_trip(self, ctx):
        # The reason write_file exists: no shell quoting, so content arrives byte-for-byte.
        content = 'print("it\'s $5")\n`cmd` \\n $(rm -rf /) "EOF"\n'
        write_file(ctx, "tricky.py", content)
        assert read_file(ctx, "tricky.py") == content

    @pytest.mark.parametrize("path", ESCAPES[1:])  # ".." alone is a directory, not a file target
    def test_cannot_write_outside(self, ctx, workspace, path):
        before = set(os.listdir(workspace.parent))
        with pytest.raises(PermissionError):
            write_file(ctx, path, "pwned")
        assert set(os.listdir(workspace.parent)) == before  # nothing was created next to the workspace

    def test_blocked_write_creates_no_dirs(self, ctx, workspace):
        with pytest.raises(PermissionError):
            write_file(ctx, "../newdir/x.txt", "pwned")
        assert not (workspace.parent / "newdir").exists()


class TestNamedFolders:
    """With ToolContext.folders (a symphony session's), every path starts with a folder's name."""

    @pytest.fixture
    def fctx(self, tmp_path):
        from orchestra.sandbox import Unsandboxed
        from orchestra.tools.base import Folder, ToolContext
        content = tmp_path.resolve() / "symphony" / "content"
        (content / "static").mkdir(parents=True)
        (content / "plan.md").write_text("the plan")
        (content / "static" / "rules.md").write_text("the rules")
        scratch = tmp_path.resolve() / "scratch"
        scratch.mkdir()
        folders = (Folder("content", content, writable=True), Folder("static", content / "static", writable=False),
                   Folder("scratch", scratch, writable=True))
        return ToolContext(workspace=scratch, sandbox=Unsandboxed(), folders=folders)

    def test_a_path_starts_with_a_folders_name(self, fctx):
        assert read_file(fctx, "content/plan.md") == "the plan"
        assert read_file(fctx, "static/rules.md") == "the rules"
        assert read_file(fctx, "./content/plan.md") == "the plan"

    def test_writing_a_writable_folder(self, fctx):
        write_file(fctx, "content/notes/day1.md", "hi")
        write_file(fctx, "scratch/draft.md", "draft")
        assert read_file(fctx, "content/notes/day1.md") == "hi"
        assert (fctx.workspace / "draft.md").read_text() == "draft"

    @pytest.mark.parametrize("path", ["static/rules.md", "static/new.md", "content/static/rules.md", "content/static/new.md",
                                      "content/x/../static/rules.md"])
    def test_a_read_only_folder_cant_be_written_whichever_name_reaches_it(self, fctx, path):
        with pytest.raises(PermissionError, match="static/, which is read-only"):
            write_file(fctx, path, "changed")
        assert read_file(fctx, "static/rules.md") == "the rules"

    @pytest.mark.parametrize("path", ["plan.md", "nowhere/plan.md", "/etc/passwd", "", "../content/plan.md"])
    def test_a_path_without_a_folder_name_is_refused(self, fctx, path):
        with pytest.raises(PermissionError, match=r"doesn't start with one of your folders: content/, static/, scratch/"):
            read_file(fctx, path)

    @pytest.mark.parametrize("path", ["content/../../secret", "scratch/../symphony/content/plan.md", "static/../../../x"])
    def test_a_path_cant_climb_out_of_its_folder(self, fctx, path):
        with pytest.raises(PermissionError, match="is outside"):
            read_file(fctx, path)

    def test_a_writable_folder_inside_a_read_only_one_is_writable(self, tmp_path):
        # a symphony session's scratch is its own folder inside sessions/, which is read-only
        from orchestra.sandbox import Unsandboxed
        from orchestra.tools.base import Folder, ToolContext
        sessions = tmp_path.resolve() / "sessions"
        scratch = sessions / "s1" / "workspace"
        scratch.mkdir(parents=True)
        (sessions / "s0").mkdir()
        ctx = ToolContext(workspace=scratch, sandbox=Unsandboxed(),
                          folders=(Folder("sessions", sessions, writable=False), Folder("scratch", scratch, writable=True)))
        write_file(ctx, "scratch/draft.md", "x")
        assert (scratch / "draft.md").read_text() == "x"
        with pytest.raises(PermissionError, match="sessions/, which is read-only"):
            write_file(ctx, "sessions/s0/messages.jsonl", "forged")
        write_file(ctx, "sessions/s1/workspace/also-fine.md", "y")  # it's scratch, whichever name reaches it

    def test_without_folders_nothing_changes(self, ctx, workspace):
        (workspace / "a.txt").write_text("plain")
        assert read_file(ctx, "a.txt") == "plain"


class TestOpenLink:
    def test_reads_by_name_or_names_the_links_there_are(self, tmp_path):
        from orchestra.sandbox import Unsandboxed
        from orchestra.tools.base import OpenableLink, ToolContext
        from orchestra.tools.builtin.open_link import open_link
        ctx = ToolContext(workspace=tmp_path, sandbox=Unsandboxed(), links=(OpenableLink("brief", lambda: "the brief"),))
        assert open_link(ctx, "brief") == "the brief"
        with pytest.raises(ValueError, match=r"no link 'x' \(links: brief\)"):
            open_link(ctx, "x")
        with pytest.raises(ValueError, match=r"links: none"):
            open_link(ToolContext(workspace=tmp_path, sandbox=Unsandboxed()), "x")
