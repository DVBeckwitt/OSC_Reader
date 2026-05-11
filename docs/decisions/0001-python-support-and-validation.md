# 0001: Python Support and Validation Gate

Date: 2026-05-11

Status: Accepted

## Context

The codebase uses Python 3.10 syntax and CI needs a clear, repeatable local
gate that contributors and agents can run before review. The project remains a
local scientific package and desktop app, not a hosted service.

## Decision

Support Python 3.10 and newer. Keep `setup.py` as the package metadata source
and use `pyproject.toml` for build-system, coverage, Ruff, and mypy settings.
Use `requirements-dev.txt` for direct validation tools and `constraints-dev.txt`
for transitive pins. Expose `python scripts/validate.py` as the local validation
entrypoint while keeping the underlying raw commands visible in documentation.

## Alternatives Considered

- Keep only raw validation commands. Rejected because agents and contributors
  need one stable local entrypoint that matches CI intent.
- Add a third-party task runner. Rejected because a small Python wrapper is
  enough and avoids another project-specific tool dependency.

## Consequences

- Contributors can run one local gate before review.
- CI checks the lowest and newest supported Python versions.
- Python 3.8 and 3.9 are intentionally retired.
- Raw validation commands remain documented and are not deprecated.
- Tooling changes do not alter detector I/O, conversion math, GUI behavior, or
  public Python function signatures.
