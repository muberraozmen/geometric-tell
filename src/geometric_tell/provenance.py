"""Provenance: which code and library versions made a conversation or an output.

git_commit, package_version: for the labels on every conversation (generation.py).
provenance: when and with which code an output was made, for the JSON written next to it.
"""

import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def git_commit() -> str:
    """HEAD's short hash, with "-dirty" if the working tree has uncommitted changes
    (untracked files included); "none" if there is no commit or no git."""
    repo = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        commit = git("rev-parse", "--short=12", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "none"
    return commit + ("-dirty" if git("status", "--porcelain") else "")


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def provenance() -> dict[str, str]:
    return {
        "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "git_commit": git_commit(),
        "pyrit_version": package_version("pyrit"),
        "scikit_learn_version": package_version("scikit-learn"),
    }
