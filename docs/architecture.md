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

### Desktop viewer

`OSC_Reader/OSC_Viewer.py` is the main PySide6/pyqtgraph GUI:

- file loading through the shared detector loader,
- detector, `phi/2theta`, and `q-space` displays,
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

The local command interface is intentionally small. Raw `python -m ...` and
`git diff --check` commands are the source of truth in `CONTRIBUTING.md`, and
CI mirrors those commands directly. There is no project-specific command runner
or generated wrapper script to keep in sync.

## Governance Surface

GitHub-native governance is kept in `.github/` and the repository root:

- `.github/dependabot.yml` checks Python and GitHub Actions dependencies weekly.
- `.github/pull_request_template.md` prompts contributors for validation,
  scope, docs, security, and viewer smoke-test notes.
- `SECURITY.md` documents supported branches/builds, private vulnerability
  reporting expectations, and local secret hygiene.
- The CI committed-secret scan reports only affected paths, not matched values,
  so failed Actions logs do not expose suspected secrets.

These files are process interfaces for maintainers and agents. They do not
change the Python package API, detector I/O behavior, or desktop UI behavior.

## Decision Log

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
