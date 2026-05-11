# Changelog

## Unreleased

- **Added stronger agent guardrails and validation entrypoints:**
  - Added local pre-commit hooks for Ruff, whitespace, and secret scanning.
  - Added `scripts/validate.py` and `scripts/secret_scan.py` as reusable local
    and CI validation entrypoints.
  - Added advisory mypy coverage, modest Ruff expansion, reproducible dev
    constraints, CODEOWNERS, issue forms, ADRs, optional Gitleaks config, and
    focused detector-loader tests.
  - Status: tooling and documentation feature is locally verified; no detector
    I/O, conversion, GUI, or public Python API behavior was intentionally
    changed.
  - Rollback: revert the guardrail/tooling commit; no data migration is
    involved.

- **Added agent-readiness and CI documentation:**
  - Added coding-agent guidance, contributor workflow, architecture/status
    notes, build/tool configuration, line-ending policy, and a GitHub Actions
    validation gate.
  - CI validates Python 3.10 and 3.13, runs coverage-enabled tests, compile
    checks, Ruff, whitespace checks, a focused committed-secret scan, and builds
    a distribution once on the newest supported Python version.
  - The committed-secret scan reports only affected file paths so CI logs do not
    expose matched secret values.
  - Added pinned direct dev requirements, Dependabot, SECURITY.md, a pull
    request template, and an offscreen viewer smoke test using generated
    temporary image data.
  - Python 3.8 and 3.9 support is retired in docs and package metadata because
    the codebase already uses Python 3.10 syntax.
  - Status: documentation/tooling feature is locally verified; no detector I/O,
    conversion, GUI, or public Python API behavior was intentionally changed.
  - Rollback: revert the documentation/tooling commit or install the previous
    package build; no data migration is involved.

- **Fixed detector full-extent reset in the Qt viewer:**
  - `Detector` view now keeps enough pyqtgraph range limit slack for aspect-locked images.
  - `Reset View` now returns to the full detector extent instead of clipping wide or tall detector frames.
  - Status: fixed and covered by `test_detector_full_extent_covers_edges_after_load_and_reset`.

- **Hardened log display controls:**
  - `Image Log View`, `Bottom Profile Log Y`, and `Side Profile Log X` now tolerate zero, negative, `NaN`, and infinite detector values without breaking the viewer.
  - Cached log-toggle state is restored safely before and after loading detector data.
  - Status: fixed and covered by viewer regression tests for image log data, profile log data, and cached log state.

- **Fixed negative intensity color scaling:**
  - Negative detector pixels now render as a display-only `1e20` sentinel in `Detector` view without mutating source detector data.
  - `φ/2θ` and `q-space` displays keep their converted values instead of inheriting the detector-only sentinel.
  - Automatic image color levels ignore that sentinel and ignore negative raw values.
  - The automatic intensity scale lower bound is pinned to `0`, including `Image Log View`.
  - Status: fixed and covered by viewer regression tests for linear, log, `φ/2θ`, and `q-space` display levels.

- **Fixed cached sampling overriding new detector loads:**
  - Loading a detector image now keeps the sampling reset to detector width and height instead of restoring stale cached `2θ Bins` / `φ Bins` values.
  - Status: fixed and covered by a viewer regression test with stale cached `2x2` sampling.

- **Release status:**
  - The reported `φ/2θ` regression was traced to stale cached sampling values and is fixed.
  - Existing `.osc_reader_cache.json` files do not need manual migration; stale sampling entries are ignored after a detector image loads.
  - The viewer changes are ready for local smoke testing, not production-style deployment, because this repository has no service runtime. CI now covers the automated validation gate for future changes.
  - Known follow-up from review: coordinate-stat caches should be hardened against mutable cached arrays and bounded by memory size before wider distribution.

- **Validation:**
  - Verified with `python scripts\validate.py --no-build`.
  - Verified with `python -m pytest --cov=OSC_Reader --cov-report=term-missing`.
  - Verified with `python -m compileall OSC_Reader`.
  - Verified with `python -m ruff check .`.
  - Verified with `python -m mypy`.
  - Verified with `git diff --check`.
  - Verified with local and CI-style committed-secret scans.
  - Verified with `pre-commit run --all-files`.
  - Verified with `python -m build`.

## Changes Made in the New Version 0.3.1

- **Data Reading in `convert_to_asc`:**
  - Old: Used `read_osc(filename)` to interpret the RAXIS file.
  - New: Directly reads raw file bytes using `np.fromfile` and calls `_interpret` internally, removing dependency on `read_osc` here.

- **File Validation in `convert_to_asc`:**
  - Old: Validation and error checks were deferred to `read_osc`.
  - New: Checks the first five bytes (`raw[:5]`) to verify the file is a RAXIS file before interpretation. Raises `IOError` if invalid.

- **Writing the `.asc` File:**
  - Old: Wrote all pixel data on one line per row with simple spacing.
  - New: Aligns columns based on the largest value’s width and formats the file with 10 columns per line for readability.

- **Data Interpretation with `_interpret`:**
  - Old: Pixel data was extracted without a specified offset.
  - New: Uses a `data_start_offset = 6000` to locate pixel data. Pixel data is reshaped into `(height, width)` after slicing the array from this offset.
  - Maintains the signed 16-bit interpretation logic but now tied to the known file structure.

- **Image Display in `visualize_osc_data`:**
  - Old: `imshow` used `extent=[0, data.shape[1], data.shape[0], 0]`.
  - New: `imshow` now uses `extent=[0, data.shape[1], 0, data.shape[0]]`, flipping the Y-axis for a more standard coordinate system.

- **Error Handling:**
  - Old: Depended on errors raised by `read_osc`.
  - New: Raises `IOError` earlier for non-RAXIS files and isolates interpretation errors more cleanly.

These updates streamline data reading, improve `.asc` output formatting, and clarify the axis orientation in image visualization.
