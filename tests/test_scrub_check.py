"""Tests for scripts/scrub_check.sh — the leak check that CI runs on every push."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "scrub_check.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("git") is None,
    reason="needs bash and git",
)


def _run(repo: Path, files: dict[str, str], denylist: str | None = None):
    """Track `files` plus the real script in a fresh git repo, then run the script."""
    (repo / "scripts").mkdir()
    shutil.copy(SCRIPT, repo / "scripts" / "scrub_check.sh")
    for name, text in files.items():
        (repo / name).write_text(text)
    # Drop the GIT_* variables a git hook sets: they would point at the outer repo.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, env=env)
    if denylist is not None:  # written after `git add`: the real one is gitignored
        (repo / ".scrub-denylist").write_text(denylist)
    return subprocess.run(
        ["bash", "scripts/scrub_check.sh"], cwd=repo, capture_output=True, text=True, env=env
    )


def test_clean_repo_passes(tmp_path: Path):
    r = _run(tmp_path, {"a.txt": "nothing private\n"}, denylist="secret-app\n")
    assert r.returncode == 0, r.stdout + r.stderr


def test_home_path_is_caught(tmp_path: Path):
    home = "/" + "Users/someone/notes"  # split so that this file passes the check
    r = _run(tmp_path, {"a.txt": f"see {home}\n"})
    assert r.returncode == 1
    assert "a.txt:1" in r.stdout


def test_personal_email_is_caught_but_not_github_noreply(tmp_path: Path):
    address = "someone@" + "gmail.com"  # split so that this file passes the check
    noreply = "1+me@users.noreply.github.com"
    r = _run(tmp_path, {"a.txt": f"{address}\n", "b.txt": f"{noreply}\n", "c.txt": f"{address} {noreply}\n"})
    assert r.returncode == 1
    assert "a.txt:1" in r.stdout
    assert "b.txt" not in r.stdout
    assert "c.txt:1" in r.stdout  # a no-reply address on the same line hides nothing


def test_denylist_term_is_caught_in_a_file_name(tmp_path: Path):
    r = _run(tmp_path, {"Secret-App.txt": "fine\n"}, denylist="secret-app\n")
    assert r.returncode == 1
    assert "Secret-App.txt" in r.stdout


def test_denylist_term_is_caught_in_any_case(tmp_path: Path):
    r = _run(tmp_path, {"a.txt": "the Secret-App config\n"}, denylist="secret-app\n")
    assert r.returncode == 1
    assert "a.txt:1" in r.stdout


def test_denylist_term_is_caught_inside_the_script_itself(tmp_path: Path):
    # The script leaves itself out of the generic patterns it has to spell out,
    # but a private term in it must still be reported.
    r = _run(tmp_path, {"a.txt": "fine\n"}, denylist="generic_patterns\n")
    assert r.returncode == 1
    assert "scripts/scrub_check.sh:" in r.stdout
