"""Scan repository text files for common high-risk secret patterns."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple


MAX_SCAN_BYTES = 5 * 1024 * 1024
SKIP_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "dist",
    "OSC_Reader.egg-info",
}
SECRET_PATTERNS = (
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("aws-access-key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("github-token", re.compile(r"gh[pousr]_[A-Za-z0-9_]{36,}")),
    ("slack-token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{20,}")),
    ("openai-token", re.compile(r"sk-[A-Za-z0-9]{32,}")),
)


class Finding(NamedTuple):
    path: str
    rule_id: str


def _run_git(args: list[str], root: Path) -> list[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )
    raw_paths = result.stdout.decode("utf-8", errors="replace").split("\0")
    return [path for path in raw_paths if path]


def _candidate_paths(root: Path) -> list[Path]:
    try:
        tracked_paths = _run_git(
            ["ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            root,
        )
        return [root / path for path in tracked_paths]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return [
            path
            for path in root.rglob("*")
            if path.is_file() and not any(part in SKIP_DIRS for part in path.parts)
        ]


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _looks_binary(data: bytes) -> bool:
    return b"\0" in data[:2048]


def _scan_path(path: Path, root: Path) -> list[Finding]:
    try:
        data = path.read_bytes()
    except (OSError, PermissionError):
        return []

    if len(data) > MAX_SCAN_BYTES or _looks_binary(data):
        return []

    text = data.decode("utf-8", errors="ignore")
    relative = _relative_path(path, root)
    return [
        Finding(relative, rule_id)
        for rule_id, pattern in SECRET_PATTERNS
        if pattern.search(text)
    ]


def scan_paths(paths: list[Path], *, root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths:
        if path.is_file():
            findings.extend(_scan_path(path, root))
    return sorted(set(findings))


def format_findings(findings: list[Finding]) -> str:
    paths = sorted({finding.path for finding in findings})
    return "Potential secret pattern found in file(s):\n" + "\n".join(paths)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Specific files to scan.")
    parser.add_argument(
        "--root",
        default=".",
        help="Repository root used for discovery and relative output paths.",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    paths = [Path(path) for path in args.paths] if args.paths else _candidate_paths(root)
    findings = scan_paths(paths, root=root)
    if findings:
        print(format_findings(findings), file=sys.stderr)
        return 1

    print("No secret patterns found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
