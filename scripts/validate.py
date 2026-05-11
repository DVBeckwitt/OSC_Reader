"""Run the local validation gate used by contributors and CI."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple


REPO_ROOT = Path(__file__).resolve().parents[1]


class ValidationCommand(NamedTuple):
    name: str
    argv: list[str]


def build_commands(*, include_build: bool) -> list[ValidationCommand]:
    commands = [
        ValidationCommand(
            "tests",
            [sys.executable, "-m", "pytest", "--cov=OSC_Reader", "--cov-report=term-missing"],
        ),
        ValidationCommand("compile", [sys.executable, "-m", "compileall", "OSC_Reader"]),
        ValidationCommand("ruff", [sys.executable, "-m", "ruff", "check", "."]),
        ValidationCommand("mypy", [sys.executable, "-m", "mypy"]),
        ValidationCommand("whitespace", ["git", "diff", "--check"]),
        ValidationCommand("secret-scan", [sys.executable, "scripts/secret_scan.py"]),
    ]
    if include_build:
        commands.append(ValidationCommand("build", [sys.executable, "-m", "build"]))
    return commands


def _command_by_name(name: str) -> ValidationCommand:
    commands = {command.name: command for command in build_commands(include_build=True)}
    try:
        return commands[name]
    except KeyError as exc:
        valid = ", ".join(sorted(commands))
        raise SystemExit(f"Unknown validation command {name!r}. Valid commands: {valid}") from exc


def run_command(command: ValidationCommand) -> int:
    print(f"==> {command.name}: {' '.join(command.argv)}", flush=True)
    result = subprocess.run(command.argv, cwd=REPO_ROOT, check=False)
    return result.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true", help="Skip source/wheel build.")
    parser.add_argument("--only", help="Run a single validation command by name.")
    parser.add_argument("--list", action="store_true", help="List validation command names.")
    args = parser.parse_args(argv)

    commands = (
        [_command_by_name(args.only)]
        if args.only
        else build_commands(include_build=not args.no_build)
    )

    if args.list:
        for command in commands:
            print(command.name)
        return 0

    for command in commands:
        returncode = run_command(command)
        if returncode:
            return returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
