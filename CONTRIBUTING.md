# Contributing

Thanks for improving `OSC_Reader`. This project is a local scientific Python
tool with a desktop Qt viewer, so changes should stay easy to verify on a
developer workstation.

## Local Setup

Use Python 3.10 or newer. The codebase uses modern Python syntax and CI
validates the supported range explicitly.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements-dev.txt
```

Optional analysis helpers require extra scientific packages listed in the
README. Install them only when working on `OSC_Reader/tools.py`,
`OSC_Reader/peak_analysis.py`, or the legacy viewer.

## Development Workflow

1. Keep changes narrowly scoped to the issue or task.
2. Prefer modifying existing docs or scripts before adding new surfaces.
3. Add or update tests for Python behavior changes.
4. Run the local validation gate before review.
5. Include manual viewer notes when touching GUI behavior.

## Local Validation

Run the local gate before review:

```powershell
python -m pytest --cov=OSC_Reader --cov-report=term-missing
python -m compileall OSC_Reader
python -m ruff check .
git diff --check
python -m build
```

Use `python -m ruff format .` for intentional formatting-only changes. Keep
formatting-only changes separate from behavior changes.

## Manual Viewer Checks

Run these when changing `OSC_Reader/OSC_Viewer.py`,
`OSC_Reader/angle_space.py`, detector loading, or cache behavior:

1. Launch the viewer with `python -m OSC_Reader.OSC_Viewer`.
2. Open a representative detector image.
3. Verify `Detector`, `phi/2theta`, and `q-space` view switching.
4. Verify `Reset View` shows the full detector frame.
5. Toggle image and profile log controls.
6. Pick a beam center and confirm converted views refresh.
7. Draw, move, resize, and delete at least one ROI in `phi/2theta` view.
8. Save the main image and ROI figure when relevant.

## Pull Request Checklist

- [ ] The change is limited to the intended scope.
- [ ] The local validation gate passes.
- [ ] README or docs were updated for changed commands, behavior, or APIs.
- [ ] Viewer changes include manual smoke-test notes.
- [ ] No secrets, private datasets, cache files, or accidental archives were
      committed.
- [ ] Security-sensitive changes follow `SECURITY.md`.

## Release and Rollback Status

`OSC_Reader` ships as a local Python package and desktop application. There is
no production service, database migration, or hosted deployment path in this
repository. Release readiness means the CI-equivalent local gate passes and a
wheel/source distribution builds successfully. CI also runs a focused scan for
common committed secret patterns and Dependabot checks Python and GitHub Actions
dependencies weekly.

Rollback for an internal package release is to install the previous wheel or
source distribution, or to revert the responsible git commit. No user data
migration is required for the current documentation, tooling, or viewer-fix
status.

## Review Expectations

Review should prioritize scientific correctness, parser compatibility, GUI
regressions, cache invalidation, dependency changes, and whether the documented
commands still match the repository.
