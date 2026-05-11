## Summary

-

## Validation

- [ ] `python scripts/validate.py`
- [ ] `python -m pip install -r requirements-dev.txt`
- [ ] `python -m pytest --cov=OSC_Reader --cov-report=term-missing`
- [ ] `python -m compileall OSC_Reader`
- [ ] `python -m ruff check .`
- [ ] `python -m mypy`
- [ ] `git diff --check`
- [ ] `python scripts/secret_scan.py`
- [ ] `python -m build`

## Scope Checks

- [ ] README, CONTRIBUTING, AGENTS, or architecture docs were updated if commands, behavior, or APIs changed.
- [ ] Viewer changes include manual or automated smoke-test notes.
- [ ] No secrets, private datasets, cache files, generated build output, or accidental archives are included.
- [ ] Public Python interfaces are unchanged, or the compatibility impact is documented.

## Notes for Reviewers

-
