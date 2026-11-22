"""The bash tool: execution in the workspace, output handling, timeouts. (Approval is tested in test_policy.py.)"""

import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from orchestra.tools.base import MAX_OUTPUT_CHARS
from orchestra import sandbox
from orchestra.sandbox import Seatbelt, Unsandboxed
from orchestra.tools import ToolContext
from orchestra.tools.base import ALLOWED_ENV, agent_env
from orchestra.tools.builtin.shell import bash


class TestExecution:
    def test_runs_in_workspace(self, ctx, workspace):
        assert bash(ctx, "pwd").splitlines()[0] == str(workspace)

    def test_can_see_workspace_files(self, ctx, workspace):
        (workspace / "present.txt").write_text("")
        assert "present.txt" in bash(ctx, "ls")

    def test_reports_exit_code_zero(self, ctx):
        assert bash(ctx, "true").endswith("(exit code 0)")

    def test_reports_nonzero_exit_code(self, ctx):
        assert bash(ctx, "exit 3").endswith("(exit code 3)")

    def test_captures_stdout_and_stderr(self, ctx):
        out = bash(ctx, "echo to-out; echo to-err >&2")
        assert "to-out" in out and "to-err" in out

    def test_shell_features_work(self, ctx):
        assert bash(ctx, "echo a | tr a b && echo $((2 + 3))").startswith("b\n5")

    def test_stdin_is_closed(self, ctx):
        # A command that reads stdin must get EOF at once, not hang until the timeout.
        start = time.monotonic()
        out = bash(ctx, "cat", timeout=10)
        assert time.monotonic() - start < 5
        assert out.endswith("(exit code 0)")

    def test_long_output_is_truncated(self, ctx):
        out = bash(ctx, f"python3 -c \"print('x' * {MAX_OUTPUT_CHARS * 2})\"")
        assert "characters omitted" in out
        assert out.endswith("(exit code 0)")  # the tail, with the exit code, survives truncation

    def test_recreates_missing_workspace(self, ctx, workspace):
        workspace.rmdir()
        assert bash(ctx, "true").endswith("(exit code 0)")
        assert workspace.is_dir()


class TestTimeout:
    def test_slow_command_is_killed(self, ctx):
        start = time.monotonic()
        assert bash(ctx, "sleep 10", timeout=1) == "Command timed out after 1s and was killed."
        assert time.monotonic() - start < 5

    def test_timeout_kills_child_processes(self, ctx):
        marker = f"sleep 3{uuid.uuid4().int % 1000:03d}"  # unique, so we only ever find our own process
        try:
            bash(ctx, f"{marker}; echo done", timeout=1)
            time.sleep(0.3)
            survivors = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True).stdout
            assert survivors == ""
        finally:
            subprocess.run(["pkill", "-f", marker])


class TestNoLongerAsks:
    def test_runs_without_prompting(self, ctx, answer_prompt):
        # Approval moved to the Policy. Called directly, bash(ctx, ) just runs.
        prompts = answer_prompt("n")
        assert bash(ctx, "echo hi").startswith("hi")
        assert prompts == []


class TestEnvironment:
    """Agent commands see an allowlisted environment: no secrets, not the harness's own Python."""

    def test_secrets_are_not_visible(self, ctx, monkeypatch):
        monkeypatch.setenv("OMLX_API_KEY", "sk-should-never-leak")
        monkeypatch.setenv("SOME_TOKEN", "also-secret")
        out = bash(ctx, 'echo "[$OMLX_API_KEY][$SOME_TOKEN]"')
        assert out.startswith("[][]")
        assert "sk-should-never-leak" not in bash(ctx, "env")

    def test_only_allowlisted_variables(self, ctx, monkeypatch):
        monkeypatch.setenv("RANDOM_HARNESS_SETTING", "x")
        names = {line.split("=", 1)[0] for line in bash(ctx, "env").splitlines() if "=" in line}
        # the shell itself adds a few (PWD, SHLVL, _), nothing else from the harness
        assert names - set(ALLOWED_ENV) <= {"PWD", "OLDPWD", "SHLVL", "_"}

    def test_allowlisted_variables_pass_through(self, ctx, monkeypatch):
        monkeypatch.setenv("HOME", "/tmp/fake-home")
        assert bash(ctx, "echo $HOME").startswith("/tmp/fake-home")

    def test_harness_venv_is_not_on_path(self, ctx):
        harness_bin = str(Path(sys.prefix) / "bin")
        assert harness_bin not in bash(ctx, "echo $PATH").split("\n")[0].split(":")
        assert "VIRTUAL_ENV" not in bash(ctx, "env")

    def test_path_kept_when_harness_is_not_in_a_venv(self, monkeypatch):
        monkeypatch.setattr(sys, "prefix", sys.base_prefix)
        monkeypatch.setenv("PATH", "/a/bin:/b/bin")
        assert agent_env()["PATH"] == "/a/bin:/b/bin"

    def test_venv_entry_removed_from_path(self, monkeypatch):
        venv_bin = str(Path(sys.prefix) / "bin")
        monkeypatch.setenv("PATH", f"{venv_bin}:/usr/bin:/bin")
        if sys.prefix != sys.base_prefix:
            assert agent_env()["PATH"] == "/usr/bin:/bin"

    def test_missing_variables_are_simply_absent(self, monkeypatch):
        monkeypatch.delenv("LC_ALL", raising=False)
        assert "LC_ALL" not in agent_env()



class TestSandboxed:
    """bash with a Seatbelt sandbox in its context: confined to the workspace (macOS only)."""

    pytestmark = __import__("pytest").mark.skipif(not sandbox.available(), reason="needs macOS sandbox-exec")

    def sandboxed(self, workspace, **env):
        return ToolContext(workspace, sandbox=Seatbelt(home=workspace.parent), env=env)

    def test_runs_normally_in_the_workspace(self, workspace):
        out = bash(self.sandboxed(workspace), "echo ok > f.txt && cat f.txt")
        assert out.startswith("ok") and out.endswith("(exit code 0)")

    def test_cannot_write_outside(self, workspace):
        out = bash(self.sandboxed(workspace), "echo pwned > ../escape.txt")
        assert "Operation not permitted" in out
        assert not (workspace.parent / "escape.txt").exists()

    def test_cannot_read_outside(self, workspace):
        (workspace.parent / "secret.txt").write_text("TOP SECRET")
        out = bash(self.sandboxed(workspace), "cat ../secret.txt")
        assert "Operation not permitted" in out and "TOP SECRET" not in out

    def test_sandbox_tmpdir_wins_over_the_environments(self, workspace):
        out = bash(self.sandboxed(workspace, TMPDIR="/somewhere/else"), "echo $TMPDIR")
        assert out.startswith(str(workspace.resolve() / ".tmp"))

    def test_environment_variables_still_apply(self, workspace):
        assert bash(self.sandboxed(workspace, GREETING="hello"), "echo $GREETING").startswith("hello")

    def test_timeout_still_kills(self, workspace):
        assert bash(self.sandboxed(workspace), "sleep 10", timeout=1) == "Command timed out after 1s and was killed."


class TestNamedFolders:
    """bash with named folders (a symphony session's): the paths the file tools take work in a command."""

    @pytest.fixture
    def named(self, tmp_path):
        from orchestra.tools.base import Folder
        content, static, scratch = tmp_path / "content", tmp_path / "content" / "static", tmp_path / "s1" / "workspace"
        for folder in (static, scratch):
            folder.mkdir(parents=True)
        (content / "plan.md").write_text("the plan\n")
        folders = (Folder("content", content, writable=True), Folder("static", static, writable=False),
                   Folder("scratch", scratch, writable=True))
        return ToolContext(workspace=scratch, sandbox=Unsandboxed(), folders=folders, folders_dir=tmp_path / "s1" / "folders")

    def test_a_file_tool_path_works_in_a_command(self, named):
        assert bash(named, "cat content/plan.md").startswith("the plan")
        assert bash(named, "echo draft > scratch/draft.md && cat scratch/draft.md").startswith("draft")
        assert (named.workspace / "draft.md").read_text() == "draft\n"

    def test_it_runs_in_a_folder_that_holds_exactly_its_folders(self, named):
        assert bash(named, "ls").splitlines()[:3] == ["content", "scratch", "static"]
        assert bash(named, "pwd -P").splitlines()[0] == str(named.folders_dir.resolve())

    def test_a_folder_added_later_gets_its_shortcut(self, named, tmp_path):
        from dataclasses import replace
        from orchestra.tools.base import Folder
        bash(named, "true")
        (tmp_path / "project").mkdir()
        (tmp_path / "project" / "app.py").write_text("print(1)\n")
        more = replace(named, folders=(*named.folders, Folder("code", tmp_path / "project", writable=True)))
        assert bash(more, "cat code/app.py").startswith("print(1)")

    def test_a_shortcut_that_points_elsewhere_is_replaced(self, named, tmp_path):
        named.folders_dir.mkdir(parents=True)
        (named.folders_dir / "content").symlink_to(tmp_path)  # stale: not where content is
        assert bash(named, "cat content/plan.md").startswith("the plan")

    def test_each_folders_full_path_is_also_a_variable(self, named):
        content = named.folders[0].path
        assert named.command_env()["CONTENT"] == str(content)
        assert bash(named, "cd scratch && cat $CONTENT/plan.md").startswith("the plan")  # after a cd, the variable still works
        assert (named.writable_folders(), named.read_only_folders()) == ((content, named.workspace), (content / "static",))

    def test_with_nowhere_for_shortcuts_it_runs_in_the_workspace(self, named):
        from dataclasses import replace
        assert bash(replace(named, folders_dir=None), "pwd -P").splitlines()[0] == str(named.workspace.resolve())

    def test_without_folders_there_are_none(self, ctx):
        assert "CONTENT" not in ctx.command_env() and ctx.writable_folders() == ()

    @pytest.mark.skipif(not sandbox.available(), reason="needs macOS sandbox-exec")
    def test_the_sandbox_follows_a_shortcut_to_the_real_folder(self, named, tmp_path):
        from dataclasses import replace
        boxed = replace(named, sandbox=Seatbelt(home=tmp_path.resolve()))  # a stand-in home holding all of it
        (named.folders[1].path / "rules.md").write_text("the rules\n")
        assert bash(boxed, "echo more >> content/plan.md && cat content/plan.md static/rules.md").endswith("(exit code 0)")
        assert "Operation not permitted" in bash(boxed, "echo x > static/rules.md")
        assert "Operation not permitted" in bash(boxed, "echo x > content/static/rules.md")
        assert "Operation not permitted" in bash(boxed, "echo x > beside-the-shortcuts.md")
