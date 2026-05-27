# 0003: Headless Grazing-Incidence Diagnostics

Date: 2026-05-27

Status: Accepted

## Context

The existing angle-space pipeline can load detector images, convert detector
pixels to `phi/2theta`, and convert those maps to `q_r/q_z`. That is not enough
to diagnose grazing-incidence features whose motion is best expressed as exit
angle `alpha_f` across an incident-angle series.

The required workflow needs raw detector pixels, raw support diagnostics, and a
batch tracker that can compare measured peak motion against horizon,
Yoneda/exit-critical, specular, fixed-detector, and fixed-`q_z` hypotheses.
Saved radial integrations are out of scope because they have already mixed the
vertical-exit-angle information needed for this diagnostic.

## Decision

Add `OSC_Reader.grazing_incidence` as a headless numerical module instead of
modifying `angle_space.py` or the Qt viewer. The module exposes:

- flat-detector pixel-center coordinate maps for `eta`, `alpha_f`, `q_z`,
  signed `q_y`, and nonnegative `q_parallel_abs`,
- `alpha_f` and `alpha_f/q_y` integrations that preserve `sum_signal`,
  `sum_normalization`, and `count`,
- `NaN` intensity for zero-support bins,
- finite input validation for geometry, incident angle, and critical angle,
- peak tracking with auditable residuals and conservative `unknown`
  classification when residuals exceed thresholds.

Add `scripts/track_gi_series.py` as the local CSV batch entrypoint. It resolves
relative detector paths from the CSV directory, supports `.npy` arrays for
lightweight tests and simple array workflows, records row-level errors, and
returns nonzero when no usable peaks are found unless `--allow-empty-result` is
explicitly passed.

## Alternatives Considered

### Add a Qt GI Viewer Mode First

- Pros: immediate visual inspection inside the desktop viewer.
- Cons: couples new numerical behavior to a large stateful UI before the
  coordinate contract and diagnostic output are proven.
- Rejected: the first useful slice is headless correctness and batch tracking.

### Extend `angle_space.py`

- Pros: keeps all detector coordinate math in one module.
- Cons: `angle_space.py` already contains high-risk caking, cache, numba, and
  fallback paths. Changing it would increase the blast radius for existing
  `phi/2theta` and `q-space` behavior.
- Rejected: the GI coordinate layer is separate and does not replace the exact
  angle-space splitter.

### Keep `eta_tolerance_deg`

- Pros: could have been used as a future classification knob.
- Cons: the implementation had no behavior attached to it, making the public
  interface misleading.
- Rejected: remove the pre-release option before committing the feature.

## Consequences

- The GI workflow is available through Python APIs and a local CSV script, but
  not through the Qt viewer.
- Simulated and measured detector images can be processed through the same
  headless path before comparing peak motion.
- Empty support and normalization artifacts remain auditable because raw
  support arrays are first-class outputs.
- Rollback is straightforward: revert this additive module, lazy exports, CLI,
  tests, and docs without changing existing detector, angle-space, or viewer
  behavior.
