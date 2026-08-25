# Architecture

`OSC_Reader` is a Python package plus a local Qt desktop viewer. It is not a
web service, and it does not expose a network API. The public interface is the
Python package surface exported from `OSC_Reader/__init__.py`, the desktop
viewer module, and the Windows launcher scripts.

## Module Responsibilities

### Package facade

`OSC_Reader/__init__.py` exposes core detector I/O eagerly and optional analysis
symbols lazily. Keep this boundary lightweight so `import OSC_Reader` works
without every optional scientific dependency installed.

### Native detector parser

`OSC_Reader/OSC_Reader.py` handles Rigaku `.osc` parsing and export helpers:

- validates the RAXIS file signature,
- reads binary header values and detector dimensions,
- interprets the pixel payload from the expected offset,
- writes `.asc` exports and preview images.

Changes here should be checked against `Validation/Methodology.md`.

### Shared detector loading

`OSC_Reader/image_import.py` is the loader boundary used by the viewer and
public API:

- `.osc` files use the native parser,
- other detector formats route through FabIO,
- loaded images are normalized to 2D arrays,
- provenance metadata is returned in `DetectorImageLoadResult`.

### Conversion engine

`OSC_Reader/angle_space.py` contains detector-to-angle and q-space conversion:

- detector geometry dataclasses,
- exact detector-to-cake integration,
- q-space rebinning,
- coordinate uncertainty helpers,
- cache keys for coordinate statistics and q-space maps,
- numba-backed fast paths plus pure-Python fallbacks.

This module is numerical infrastructure. Preserve observable API behavior unless
the change is intentional and covered by tests or validation notes.

### Grazing-incidence diagnostics

`OSC_Reader/grazing_incidence.py` is a headless analysis layer for
grazing-incidence detector images:

- maps detector pixel centers to `eta`, `alpha_f`, `q_z`, signed `q_y`, and
  nonnegative `q_parallel_abs`,
- uses an explicit pixel-center beam convention where pixel `(0, 0)` has center
  coordinate `(0.5, 0.5)`,
- keeps vertical and horizontal sign conventions explicit through geometry
  fields,
- bins `alpha_f` profiles and `alpha_f/q_y` maps while returning
  `intensity`, `sum_signal`, `sum_normalization`, and `count`,
- uses `NaN` intensity for zero-support bins so support gaps are visible,
- validates geometry and model angles as finite values before computing maps or
  residuals,
- scores incident-angle peak series against specular, Yoneda/exit-critical,
  fixed-detector, and fixed-`q_z` hypotheses, returning `unknown` when the
  residuals do not meet configured classification thresholds.

This module intentionally does not modify the Qt viewer and does not replace
the exact `phi/2theta` splitter in `angle_space.py`.

### Desktop viewer

`OSC_Reader/OSC_Viewer.py` is the main PySide6/pyqtgraph GUI:

- file loading through the shared detector loader, including `.osc` drag-and-drop replacement,
- detector, `phi/2theta`, and `q-space` displays,
- display-only logarithmic detector normalization with a weak-signal contrast
  stretch that preserves raw counts for analysis,
- clean main-image export without viewer overlays,
- beam-center selection,
- ROI drawing and profile comparison,
- viewer cache handling,
- offscreen-testable helper behavior.

Viewer changes often involve coupled state across image display, conversion
results, profile plots, and cached settings. Keep edits narrow and verify with
both tests and manual smoke checks.

### Optional analysis helpers

`OSC_Reader/tools.py`, `OSC_Reader/peak_analysis.py`, and `OSC_Reader/viewer.py`
support optional workflows such as pyFAI integration, plotting, peak fitting,
and legacy matplotlib visualization. These modules may require packages that
are not installed by the minimal core workflow.

## Data and Validation

`Validation/Methodology.md` documents parity checks between `OSC_Reader` output
and Rigaku CrystalClear output for generated 16-bit values. The generated `.asc`
files in `Validation/` are tracked validation artifacts, unlike ordinary local
detector data.

Raw detector data, generated previews, local cache files, and private datasets
should stay out of version control unless they are intentionally added as small,
reviewed validation fixtures.

## Command and Tooling Surface

The local command interface is intentionally small. `python scripts/validate.py`
is the one-command validation entrypoint for contributors and agents, and the
raw `python -m ...`, `git diff --check`, and secret-scan commands remain listed
in `CONTRIBUTING.md` for transparency. `python scripts/track_gi_series.py` is a
focused analysis entrypoint for CSV-driven grazing-incidence peak tracking. The
tracker resolves relative detector paths from the CSV file directory, records
row-level errors in its output, and returns nonzero for all-empty results unless
the caller passes `--allow-empty-result`. CI mirrors validation gates directly
where it needs pull-request-aware behavior. This is an additive workflow
migration, not a deprecation of the raw commands or any released public Python
package interface.

## Governance Surface

GitHub-native governance is kept in `.github/` and the repository root:

- `.github/dependabot.yml` checks Python and GitHub Actions dependencies weekly.
- `.github/CODEOWNERS` assigns default review ownership.
- `.github/ISSUE_TEMPLATE/` provides structured bug and feature intake forms.
- `.github/pull_request_template.md` prompts contributors for validation,
  scope, docs, security, and viewer smoke-test notes.
- `.pre-commit-config.yaml` runs local Ruff, whitespace, and secret-scan
  guardrails.
- `.gitleaks.toml` lets maintainers run optional Gitleaks scans with the
  default Gitleaks rule set.
- `SECURITY.md` documents supported branches/builds, private vulnerability
  reporting expectations, and local secret hygiene.
- `scripts/secret_scan.py` is the shared local/CI committed-secret scan and
  reports only affected paths, not matched values, so failed logs do not expose
  suspected secrets.

These files are process interfaces for maintainers and agents. They do not
change the Python package API, detector I/O behavior, or desktop UI behavior.

## Decision Log

Architecture decisions are tracked as ADRs in `docs/decisions/`.

- [0001: Python Support and Validation Gate](decisions/0001-python-support-and-validation.md)
- [0002: Agent Guardrails and Repository Governance](decisions/0002-agent-guardrails-and-repository-governance.md)

### 2026-05-22: Viewer `.osc` drag-and-drop replacement

Status: accepted.

Decision: support replacing the current detector image by dropping one local
`.osc` file onto the open Qt viewer. The implementation reuses the existing
viewer loader path, rejects unsupported drop payloads, and avoids filesystem
checks during drag hover so the UI thread is not tied to repeated disk or
OneDrive metadata lookups. File existence is checked on drop.

Review follow-up: the performance-sensitive hover path keeps filesystem checks
out of drag-enter and drag-move events. Smoke coverage uses a one-off mock drop
event, while the event-filter regression tests keep a single local fake for
child-widget routing; no shared test helper file was added.

Migration and rollback: no detector data, cache, packaging, or public Python
API migration is required. Rollback is reverting the viewer change or
installing a previous package build.

### 2026-05-22: Clean main image save export

Status: accepted.

Decision: `Save Image` renders and saves the `ImageItem` buffer directly
instead of exporting the live scene or overlay-owning plot item. This keeps the
saved detector, `phi/2theta`, or `q-space` image free of crosshair lines,
beam-center markers, ROI graphics, mouse cursor state, axes, and other viewer
overlays. The ROI profile dialog keeps its separate `Save Figure` behavior
because that output is explicitly an overlay/profile figure.

Migration and rollback: no detector data, cache, packaging, or public Python
API migration is required. Rollback is reverting the viewer export target
change.

### 2026-05-11: Agent-readiness tooling and Python support

Status: accepted.

Decision: keep packaging metadata in `setup.py`, add `pyproject.toml` only for
build-system, test coverage, and tool configuration, validate pull requests
with GitHub Actions, and document Python 3.10+ as the supported runtime.
Python 3.8 and 3.9 support is retired because the codebase already uses Python
3.10 syntax.

Alternatives considered:

- Keep advertising Python 3.8 support. Rejected because it would require either
  adding unavailable CI coverage or rewriting existing syntax for a runtime the
  code no longer actually supports.
- Add a `justfile` command layer. Rejected because CI already uses raw commands
  and an optional local command runner adds another interface agents must learn.

Consequences: contributors and agents have one documented validation gate, CI
checks the lowest and newest supported Python versions, coverage has a measured
baseline, security scan failures avoid echoing matched values, and rollback
remains a normal package or git revert because no runtime data migration is
involved.

## Architectural Risks

- `OSC_Reader/OSC_Viewer.py` is a large stateful module. Future work should
  avoid broad formatting or unrelated refactors in the same change as behavior
  edits.
- `OSC_Reader/angle_space.py` mixes public API, cache behavior, numerical
  kernels, and optional numba acceleration. Changes should be small and covered
  by focused tests.
- Cache keys depend on geometry, axes, masks, and q-space parameters. Changing
  cache inputs can affect correctness and memory behavior.
- Optional dependency loading is part of the public import contract; importing
  the package should stay lightweight.
