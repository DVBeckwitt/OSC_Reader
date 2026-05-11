# 0002: Agent Guardrails and Repository Governance

Date: 2026-05-11

Status: Accepted

## Context

The repository is maintained by people and coding agents. Agents need compact
entry context, clear ownership, structured issue intake, safe pre-commit checks,
and secret scanning that does not leak suspected secret values into logs.

## Decision

Keep `AGENTS.md` as the first agent context file. Add GitHub-native governance
with CODEOWNERS, issue forms, and a pull request checklist. Add local
pre-commit hooks for Ruff, whitespace, and secret scanning. Add
`scripts/secret_scan.py` as the shared committed-secret scanner for local use
and CI, and keep `.gitleaks.toml` available for maintainers who run Gitleaks.

## Alternatives Considered

- Keep the secret scan inline in GitHub Actions. Rejected because duplicated
  logic would drift from local checks and make failures harder to reproduce.
- Require Gitleaks as a Python dev dependency. Rejected because Gitleaks is
  distributed as its own tool; the repository should support it without making
  every Python contributor install it.

## Consequences

- Repository process interfaces are explicit and easy for agents to discover.
- Secret scan failures report affected paths only, not matched values.
- CODEOWNERS and issue forms improve review routing and issue quality without
  changing package behavior.
- Gitleaks remains optional because it is distributed as its own tool rather
  than a Python dev dependency.
