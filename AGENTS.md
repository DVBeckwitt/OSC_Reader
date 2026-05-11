# Agent Guide

This guide is the first file to read before changing `OSC_Reader`. It is a
compact operating map for coding agents; the README remains the full user and
developer overview.

## Project Snapshot

- Purpose: local Python package and desktop viewer for Rigaku R-AXIS `.osc`
  detector images plus common 2D diffraction formats.
- Runtime: Python 3.10+, NumPy, numba, FabIO, OpenCV, PySide6, pyqtgraph.
- Packaging: `setup.py` is still the package metadata source.
- UI: `OSC_Reader/OSC_Viewer.py` is a local Qt desktop app, not a web frontend.
- APIs: there are Python module interfaces only; there is no HTTP API.

## Repository Map

- `OSC_Reader/OSC_Reader.py` - native `.osc` parser and export helpers.
- `OSC_Reader/image_import.py` - shared detector loader for `.osc` and FabIO
  formats.
- `OSC_Reader/angle_space.py` - detector-to-angle and q-space conversion engine.
- `OSC_Reader/OSC_Viewer.py` - main PySide6/pyqtgraph desktop viewer.
- `OSC_Reader/tools.py`, `OSC_Reader/peak_analysis.py`, `OSC_Reader/viewer.py`
  - optional analysis and legacy visualization helpers.
- `tests/` - `unittest` tests collected by pytest, including offscreen Qt
  regression coverage.
- `Validation/` - validation notes, notebook, and generated comparison outputs.
- `docs/` - supporting images, ADRs, and architecture documentation.
- `scripts/` - local validation and secret-scanning entrypoints.
- `Run_OSC_Viewer.bat` - Windows launcher.
- `Register_OSC_Default_App.bat` - Windows user-level `.osc` file association.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements-dev.txt
pre-commit install
```

Optional analysis features require extra scientific packages documented in the
README. Normal local use does not require secrets, API keys, or `.env` files.

## Validation Commands

Run the focused check for your change first:

```powershell
python -m pytest -q
```

Run the full gate before handoff:

```powershell
python scripts\validate.py
```

Useful individual checks are `python -m mypy`, `python scripts\secret_scan.py`,
`git diff --check`, and `pre-commit run --all-files`.

Formatting guidance and manual viewer checks live in `CONTRIBUTING.md`.

For viewer changes, also smoke test opening the desktop viewer and switching
between `Detector`, `phi/2theta`, and `q-space` views with a representative
detector image.

CI includes a generated-image offscreen viewer smoke test, advisory type
checking, and a focused scan for common committed secret patterns. Follow
`SECURITY.md` for vulnerability or credential disclosure.

## Change Boundaries

Always:

- Keep `README.md`, `CONTRIBUTING.md`, and `docs/architecture.md` aligned when
  changing commands, package layout, or viewer behavior.
- Run tests before final handoff.
- Preserve lazy optional imports in `OSC_Reader/__init__.py`.
- Treat detector data files as local user data unless explicitly marked as
  checked-in validation artifacts.

Ask first:

- Adding or removing runtime dependencies.
- Migrating package metadata away from `setup.py`.
- Changing CI behavior or supported Python versions.
- Rewriting public Python function signatures.
- Replacing the Qt viewer architecture.

Never:

- Commit secrets, `.env` files, private keys, or local credentials.
- Commit raw detector datasets by accident.
- Remove failing tests to make validation pass.
- Reformat or refactor large modules while making an unrelated change.

## High-Risk Areas

- `OSC_Reader/angle_space.py` contains numerical geometry, cache keys, numba
  fast paths, and pure-Python fallbacks. Small observable changes can alter
  scientific output.
- `OSC_Reader/OSC_Viewer.py` is large and stateful. Viewer changes often require
  both automated offscreen tests and manual GUI checks.
- `OSC_Reader/OSC_Reader.py` parses binary `.osc` files. Preserve compatibility
  with the validation methodology unless intentionally changing the parser.
- `.osc_reader_cache.json` is local runtime state and should not be committed.

## Documentation Pointers

- Start with `README.md` for user workflows and public examples.
- Read `docs/architecture.md` before changing module boundaries.
- Read `docs/decisions/` before changing tooling, governance, or support
  policy.
- Read `CONTRIBUTING.md` before preparing a branch or pull request.
