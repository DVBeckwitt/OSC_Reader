"""Grazing-incidence detector coordinate helpers.

This module adds a headless coordinate layer for grazing-incidence diagnostics.
It does not replace the exact detector-to-angle caking implementation in
``angle_space.py``; it provides pixel-center maps and simple binned diagnostics
for reflected-beam, horizon, and exit-critical/Yoneda features.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Literal, Mapping

import numpy as np


def _require_finite_float(name: str, value: float) -> float:
    numeric = float(value)
    if not np.isfinite(numeric):
        raise ValueError(f"{name} must be finite.")
    return numeric


def _require_positive_float(name: str, value: float) -> float:
    numeric = _require_finite_float(name, value)
    if numeric <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return numeric


@dataclass(frozen=True)
class GrazingIncidenceGeometry:
    """Flat-detector geometry for grazing-incidence analysis.

    Beam-center values use detector pixel-center coordinates.
    pixel `(0, 0)` has center coordinate `(0.5, 0.5)`.
    Values are stored row first and column second.
    """

    pixel_size_mm: float
    distance_mm: float
    center_row_px: float
    center_col_px: float
    wavelength_angstrom: float = 1.5406
    vertical_direction: Literal["up", "down"] = "up"
    horizontal_direction: Literal["right", "left"] = "right"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "pixel_size_mm",
            _require_positive_float("pixel_size_mm", self.pixel_size_mm),
        )
        object.__setattr__(
            self,
            "distance_mm",
            _require_positive_float("distance_mm", self.distance_mm),
        )
        object.__setattr__(
            self,
            "center_row_px",
            _require_finite_float("center_row_px", self.center_row_px),
        )
        object.__setattr__(
            self,
            "center_col_px",
            _require_finite_float("center_col_px", self.center_col_px),
        )
        object.__setattr__(
            self,
            "wavelength_angstrom",
            _require_positive_float("wavelength_angstrom", self.wavelength_angstrom),
        )
        if str(self.vertical_direction).lower() not in {"up", "down"}:
            raise ValueError("vertical_direction must be 'up' or 'down'.")
        if str(self.horizontal_direction).lower() not in {"right", "left"}:
            raise ValueError("horizontal_direction must be 'right' or 'left'.")


@dataclass(frozen=True)
class GrazingIncidenceCoordinates:
    """Pixel-center grazing-incidence coordinate maps."""

    eta_deg: np.ndarray
    alpha_f_deg: np.ndarray
    qz_inv_angstrom: np.ndarray
    qy_inv_angstrom: np.ndarray
    q_parallel_abs_inv_angstrom: np.ndarray


@dataclass(frozen=True)
class GIProfile:
    """One-dimensional alpha_f profile with raw support diagnostics."""

    alpha_f_deg: np.ndarray
    intensity: np.ndarray
    sum_signal: np.ndarray
    sum_normalization: np.ndarray
    count: np.ndarray


@dataclass(frozen=True)
class GIMapResult:
    """Two-dimensional alpha_f/qy map with raw support diagnostics."""

    alpha_f_deg: np.ndarray
    qy_inv_angstrom: np.ndarray
    intensity: np.ndarray
    sum_signal: np.ndarray
    sum_normalization: np.ndarray
    count: np.ndarray


@dataclass(frozen=True)
class GIProfilePeak:
    """Supported alpha_f profile peak and associated diagnostics."""

    peak_index: int
    alpha_f_peak_deg: float
    eta_peak_deg: float
    qz_peak_inv_angstrom: float
    peak_height: float
    sum_signal_peak: float
    sum_normalization_peak: float
    count_peak: float


@dataclass(frozen=True)
class PeakTrackResult:
    """Incident-angle series tracking result with auditable residuals."""

    alpha_i_deg: np.ndarray
    alpha_f_peak_deg: np.ndarray
    eta_peak_deg: np.ndarray
    qz_peak_inv_angstrom: np.ndarray
    peak_height: np.ndarray
    sum_signal_peak: np.ndarray
    sum_normalization_peak: np.ndarray
    count_peak: np.ndarray
    excluded: np.ndarray
    n_used: int
    fit_slope: float
    fit_intercept_deg: float
    classification_hint: str
    specular_rms_deg: float
    yoneda_rms_deg: float
    fixed_detector_rms_deg: float
    fixed_qz_rms_inv_angstrom: float


def _shape_from_image_or_shape(image_or_shape: np.ndarray | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(image_or_shape, (tuple, list)):
        if len(image_or_shape) != 2:
            raise ValueError("image_or_shape must contain exactly two dimensions.")
        height, width = int(image_or_shape[0]), int(image_or_shape[1])
    else:
        image = np.asarray(image_or_shape)
        if image.ndim != 2:
            raise ValueError("image_or_shape must be a 2D array or a shape tuple.")
        height, width = int(image.shape[0]), int(image.shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("image_or_shape dimensions must be positive.")
    return height, width


def _validate_bins(name: str, bins: np.ndarray) -> np.ndarray:
    array = np.asarray(bins, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise ValueError(f"{name} must be a 1D array with at least two edges.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    if not np.all(np.diff(array) > 0.0):
        raise ValueError(f"{name} must be strictly increasing.")
    return array


def _prepare_weights(
    image: np.ndarray,
    *,
    normalization: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signal = np.asarray(image, dtype=np.float64)
    if signal.ndim != 2:
        raise ValueError("image must be a 2D array.")
    if normalization is None:
        norm = np.ones(signal.shape, dtype=np.float64)
    else:
        norm = np.asarray(normalization, dtype=np.float64)
        if norm.shape != signal.shape:
            raise ValueError("normalization must match image shape.")
    valid = np.isfinite(signal) & np.isfinite(norm) & (norm > 0.0)
    if mask is not None:
        mask_array = np.asarray(mask)
        if mask_array.shape != signal.shape:
            raise ValueError("mask must match image shape.")
        valid &= mask_array == 0
    return signal, norm, valid


def _divide_with_nan_for_empty_support(sum_signal: np.ndarray, sum_normalization: np.ndarray) -> np.ndarray:
    return np.divide(
        sum_signal,
        sum_normalization,
        out=np.full_like(sum_signal, np.nan, dtype=np.float64),
        where=sum_normalization > 0.0,
    )


def _assert_coordinate_shape(coordinates: GrazingIncidenceCoordinates, shape: tuple[int, int]) -> None:
    for name in (
        "eta_deg",
        "alpha_f_deg",
        "qz_inv_angstrom",
        "qy_inv_angstrom",
        "q_parallel_abs_inv_angstrom",
    ):
        if np.asarray(getattr(coordinates, name)).shape != shape:
            raise ValueError("coordinate maps must match image shape.")


def _as_1d_float(name: str, values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array.")
    return array


def _require_matching_shapes(message: str, *arrays: np.ndarray) -> None:
    first_shape = arrays[0].shape
    if any(array.shape != first_shape for array in arrays[1:]):
        raise ValueError(message)


def _rms(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(values))))


def _validate_peak_thresholds(
    min_count: int,
    min_sum_normalization: float | None,
) -> tuple[int, float | None]:
    if not isinstance(min_count, Integral) or isinstance(min_count, bool):
        raise TypeError("min_count must be an integer.")
    min_count_int = int(min_count)
    if min_count_int < 0:
        raise ValueError("min_count must be nonnegative.")
    if min_sum_normalization is None:
        return min_count_int, None
    min_sum_normalization_float = _require_finite_float(
        "min_sum_normalization",
        min_sum_normalization,
    )
    if min_sum_normalization_float < 0.0:
        raise ValueError("min_sum_normalization must be nonnegative.")
    return min_count_int, min_sum_normalization_float


def detector_to_gi_coordinates(
    image_or_shape: np.ndarray | tuple[int, int] | list[int],
    geometry: GrazingIncidenceGeometry,
    *,
    incident_angle_deg: float,
) -> GrazingIncidenceCoordinates:
    """Return pixel-center grazing-incidence coordinate maps.

    ``eta_deg`` is the detector vertical angle relative to the direct beam.
    ``alpha_f_deg`` is the exit angle relative to the sample surface.  In the
    vertical scattering plane, ``eta = incident_angle + alpha_f``.
    ``qy_inv_angstrom`` is the signed detector-horizontal in-plane component;
    ``q_parallel_abs_inv_angstrom`` is the nonnegative full in-plane magnitude.
    """

    height, width = _shape_from_image_or_shape(image_or_shape)
    rows = np.arange(height, dtype=np.float64)[:, None]
    cols = np.arange(width, dtype=np.float64)[None, :]

    pixel_size = float(geometry.pixel_size_mm)
    distance = float(geometry.distance_mm)
    horizontal_mm = ((cols + 0.5) - float(geometry.center_col_px)) * pixel_size
    if str(geometry.horizontal_direction).lower() == "left":
        horizontal_mm = -horizontal_mm

    vertical_mm = (float(geometry.center_row_px) - (rows + 0.5)) * pixel_size
    if str(geometry.vertical_direction).lower() == "down":
        vertical_mm = -vertical_mm

    path = np.sqrt(distance * distance + horizontal_mm * horizontal_mm + vertical_mm * vertical_mm)
    direct_component = distance / path
    horizontal_component = horizontal_mm / path
    vertical_component = vertical_mm / path

    eta = np.rad2deg(np.arcsin(np.clip(vertical_component, -1.0, 1.0)))

    incident_angle = _require_finite_float("incident_angle_deg", incident_angle_deg)
    alpha_i = math.radians(incident_angle)
    sin_alpha_i = math.sin(alpha_i)
    cos_alpha_i = math.cos(alpha_i)
    sin_alpha_f = (vertical_component * cos_alpha_i) - (direct_component * sin_alpha_i)
    alpha_f = np.rad2deg(np.arcsin(np.clip(sin_alpha_f, -1.0, 1.0)))

    wavevector = (2.0 * math.pi) / float(geometry.wavelength_angstrom)
    qz = wavevector * (sin_alpha_f + sin_alpha_i)
    qx = wavevector * (
        (direct_component * cos_alpha_i) + (vertical_component * sin_alpha_i) - cos_alpha_i
    )
    qy = wavevector * horizontal_component
    q_parallel_abs = np.hypot(qx, qy)

    return GrazingIncidenceCoordinates(
        eta_deg=eta.astype(np.float64, copy=False),
        alpha_f_deg=alpha_f.astype(np.float64, copy=False),
        qz_inv_angstrom=qz.astype(np.float64, copy=False),
        qy_inv_angstrom=qy.astype(np.float64, copy=False),
        q_parallel_abs_inv_angstrom=q_parallel_abs.astype(np.float64, copy=False),
    )


def expected_gi_feature_positions(
    *,
    incident_angle_deg: float,
    critical_angle_deg: float,
    distance_mm: float,
) -> Mapping[str, Mapping[str, float]]:
    """Return expected alpha_f, eta, and detector-offset positions."""

    alpha_i = _require_finite_float("incident_angle_deg", incident_angle_deg)
    alpha_c = _require_finite_float("critical_angle_deg", critical_angle_deg)
    distance = _require_positive_float("distance_mm", distance_mm)

    features = {
        "horizon": 0.0,
        "exit_critical_yoneda": alpha_c,
        "specular_reflection": alpha_i,
    }
    return {
        name: {
            "alpha_f_deg": alpha_f,
            "eta_deg": alpha_i + alpha_f,
            "offset_mm": distance * math.tan(math.radians(alpha_i + alpha_f)),
        }
        for name, alpha_f in features.items()
    }


def integrate_alpha_profile(
    image: np.ndarray,
    coordinates: GrazingIncidenceCoordinates,
    *,
    alpha_f_bins: np.ndarray,
    q_parallel_abs_max: float | None = None,
    normalization: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> GIProfile:
    """Bin image intensity into an alpha_f profile.

    Empty or zero-normalization bins return ``NaN`` intensity while preserving
    ``sum_signal``, ``sum_normalization``, and ``count`` for support diagnostics.
    """

    signal, norm, valid = _prepare_weights(image, normalization=normalization, mask=mask)
    _assert_coordinate_shape(coordinates, signal.shape)
    alpha = np.asarray(coordinates.alpha_f_deg, dtype=np.float64)
    valid &= np.isfinite(alpha)
    if q_parallel_abs_max is not None:
        qpar_abs = np.asarray(coordinates.q_parallel_abs_inv_angstrom, dtype=np.float64)
        valid &= np.isfinite(qpar_abs) & (qpar_abs <= float(q_parallel_abs_max))

    bins = _validate_bins("alpha_f_bins", alpha_f_bins)
    alpha_valid = alpha[valid]
    sum_signal, _ = np.histogram(alpha_valid, bins=bins, weights=signal[valid])
    sum_normalization, _ = np.histogram(alpha_valid, bins=bins, weights=norm[valid])
    count, _ = np.histogram(alpha_valid, bins=bins)
    count = count.astype(np.float64, copy=False)
    intensity = _divide_with_nan_for_empty_support(sum_signal, sum_normalization)
    return GIProfile(
        alpha_f_deg=0.5 * (bins[:-1] + bins[1:]),
        intensity=intensity,
        sum_signal=sum_signal,
        sum_normalization=sum_normalization,
        count=count,
    )


def integrate_alpha_qy_map(
    image: np.ndarray,
    coordinates: GrazingIncidenceCoordinates,
    *,
    alpha_f_bins: np.ndarray,
    qy_bins: np.ndarray,
    normalization: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> GIMapResult:
    """Bin image intensity into alpha_f by signed qy."""

    signal, norm, valid = _prepare_weights(image, normalization=normalization, mask=mask)
    _assert_coordinate_shape(coordinates, signal.shape)
    alpha = np.asarray(coordinates.alpha_f_deg, dtype=np.float64)
    qy = np.asarray(coordinates.qy_inv_angstrom, dtype=np.float64)
    valid &= np.isfinite(alpha) & np.isfinite(qy)

    alpha_edges = _validate_bins("alpha_f_bins", alpha_f_bins)
    qy_edges = _validate_bins("qy_bins", qy_bins)
    sum_signal, _, _ = np.histogram2d(
        alpha[valid],
        qy[valid],
        bins=(alpha_edges, qy_edges),
        weights=signal[valid],
    )
    sum_normalization, _, _ = np.histogram2d(
        alpha[valid],
        qy[valid],
        bins=(alpha_edges, qy_edges),
        weights=norm[valid],
    )
    count, _, _ = np.histogram2d(alpha[valid], qy[valid], bins=(alpha_edges, qy_edges))
    intensity = _divide_with_nan_for_empty_support(sum_signal, sum_normalization)
    return GIMapResult(
        alpha_f_deg=0.5 * (alpha_edges[:-1] + alpha_edges[1:]),
        qy_inv_angstrom=0.5 * (qy_edges[:-1] + qy_edges[1:]),
        intensity=intensity,
        sum_signal=sum_signal,
        sum_normalization=sum_normalization,
        count=count,
    )


def find_alpha_profile_peak(
    profile: GIProfile,
    *,
    incident_angle_deg: float,
    wavelength_angstrom: float = 1.5406,
    alpha_f_min_deg: float | None = None,
    alpha_f_max_deg: float | None = None,
    min_count: int = 5,
    min_sum_normalization: float | None = None,
) -> GIProfilePeak:
    """Find the highest supported finite alpha_f profile bin."""

    alpha = _as_1d_float("profile.alpha_f_deg", profile.alpha_f_deg)
    intensity = _as_1d_float("profile.intensity", profile.intensity)
    sum_signal = _as_1d_float("profile.sum_signal", profile.sum_signal)
    sum_normalization = _as_1d_float("profile.sum_normalization", profile.sum_normalization)
    count = _as_1d_float("profile.count", profile.count)
    _require_matching_shapes(
        "profile arrays must have matching shapes.",
        alpha,
        intensity,
        sum_signal,
        sum_normalization,
        count,
    )
    wavelength = _require_positive_float("wavelength_angstrom", wavelength_angstrom)
    min_count, min_sum_normalization = _validate_peak_thresholds(
        min_count,
        min_sum_normalization,
    )

    min_norm = 0.0 if min_sum_normalization is None else float(min_sum_normalization)
    supported = (
        np.isfinite(alpha)
        & np.isfinite(intensity)
        & np.isfinite(sum_signal)
        & np.isfinite(sum_normalization)
        & np.isfinite(count)
        & (count >= min_count)
        & (sum_normalization > min_norm)
    )
    if alpha_f_min_deg is not None:
        supported &= alpha >= float(alpha_f_min_deg)
    if alpha_f_max_deg is not None:
        supported &= alpha <= float(alpha_f_max_deg)
    candidate_indices = np.flatnonzero(supported)
    if candidate_indices.size == 0:
        raise ValueError("No supported finite peak was found in the alpha_f profile.")

    local_index = int(np.argmax(intensity[candidate_indices]))
    peak_index = int(candidate_indices[local_index])
    alpha_f = float(alpha[peak_index])
    alpha_i = _require_finite_float("incident_angle_deg", incident_angle_deg)
    wavevector = (2.0 * math.pi) / wavelength
    qz = wavevector * (math.sin(math.radians(alpha_i)) + math.sin(math.radians(alpha_f)))
    return GIProfilePeak(
        peak_index=peak_index,
        alpha_f_peak_deg=alpha_f,
        eta_peak_deg=alpha_i + alpha_f,
        qz_peak_inv_angstrom=qz,
        peak_height=float(intensity[peak_index]),
        sum_signal_peak=float(sum_signal[peak_index]),
        sum_normalization_peak=float(sum_normalization[peak_index]),
        count_peak=float(count[peak_index]),
    )


def track_gi_peak_series(
    *,
    alpha_i_deg: np.ndarray,
    alpha_f_peak_deg: np.ndarray,
    qz_peak_inv_angstrom: np.ndarray,
    peak_height: np.ndarray,
    sum_signal_peak: np.ndarray,
    sum_normalization_peak: np.ndarray,
    count_peak: np.ndarray,
    critical_angle_deg: float,
    qz_tolerance_inv_angstrom: float = 0.005,
    classification_max_rms_deg: float = 0.15,
    classification_max_qz_rms_inv_angstrom: float | None = None,
) -> PeakTrackResult:
    """Score tracked GI peaks against diagnostic movement hypotheses."""

    alpha_i = _as_1d_float("alpha_i_deg", alpha_i_deg)
    alpha_f = _as_1d_float("alpha_f_peak_deg", alpha_f_peak_deg)
    qz = _as_1d_float("qz_peak_inv_angstrom", qz_peak_inv_angstrom)
    peak_height_array = _as_1d_float("peak_height", peak_height)
    sum_signal_array = _as_1d_float("sum_signal_peak", sum_signal_peak)
    sum_norm_array = _as_1d_float("sum_normalization_peak", sum_normalization_peak)
    count_array = _as_1d_float("count_peak", count_peak)
    _require_matching_shapes(
        "series arrays must have matching shapes.",
        alpha_i,
        alpha_f,
        qz,
        peak_height_array,
        sum_signal_array,
        sum_norm_array,
        count_array,
    )
    critical_angle = _require_finite_float("critical_angle_deg", critical_angle_deg)
    qz_tolerance = _require_positive_float(
        "qz_tolerance_inv_angstrom",
        qz_tolerance_inv_angstrom,
    )
    classification_max_rms = _require_positive_float(
        "classification_max_rms_deg",
        classification_max_rms_deg,
    )
    classification_max_qz_rms = (
        qz_tolerance
        if classification_max_qz_rms_inv_angstrom is None
        else _require_positive_float(
            "classification_max_qz_rms_inv_angstrom",
            classification_max_qz_rms_inv_angstrom,
        )
    )

    eta = alpha_i + alpha_f
    finite = (
        np.isfinite(alpha_i)
        & np.isfinite(alpha_f)
        & np.isfinite(eta)
        & np.isfinite(qz)
        & np.isfinite(peak_height_array)
        & np.isfinite(sum_signal_array)
        & np.isfinite(sum_norm_array)
        & np.isfinite(count_array)
    )
    excluded = ~finite
    n_used = int(np.count_nonzero(finite))

    if n_used >= 2:
        fit_slope, fit_intercept = np.polyfit(alpha_i[finite], eta[finite], deg=1)
        fit_slope = float(fit_slope)
        fit_intercept = float(fit_intercept)
    else:
        fit_slope = float("nan")
        fit_intercept = float("nan")

    if n_used > 0:
        eta_used = eta[finite]
        alpha_i_used = alpha_i[finite]
        qz_used = qz[finite]
        specular_rms = _rms(eta_used - (2.0 * alpha_i_used))
        yoneda_rms = _rms(eta_used - (alpha_i_used + critical_angle))
        fixed_detector_rms = _rms(eta_used - float(np.mean(eta_used)))
        fixed_qz_rms = _rms(qz_used - float(np.mean(qz_used)))
    else:
        specular_rms = float("nan")
        yoneda_rms = float("nan")
        fixed_detector_rms = float("nan")
        fixed_qz_rms = float("nan")

    if n_used < 2:
        classification = "insufficient_finite_peaks"
    else:
        candidate_residuals = {
            "specular_reflection": (specular_rms, classification_max_rms),
            "exit_critical_yoneda": (yoneda_rms, classification_max_rms),
            "fixed_detector": (fixed_detector_rms, classification_max_rms),
            "fixed_qz": (fixed_qz_rms, classification_max_qz_rms),
        }
        finite_scores = {
            name: residual / threshold
            for name, (residual, threshold) in candidate_residuals.items()
            if np.isfinite(residual)
        }
        if finite_scores:
            best_label = min(finite_scores, key=finite_scores.__getitem__)
            best_residual, best_threshold = candidate_residuals[best_label]
            classification = (
                best_label if best_residual <= best_threshold else "unknown"
            )
        else:
            classification = "unknown"

    return PeakTrackResult(
        alpha_i_deg=np.array(alpha_i, copy=True),
        alpha_f_peak_deg=np.array(alpha_f, copy=True),
        eta_peak_deg=eta,
        qz_peak_inv_angstrom=np.array(qz, copy=True),
        peak_height=np.array(peak_height_array, copy=True),
        sum_signal_peak=np.array(sum_signal_array, copy=True),
        sum_normalization_peak=np.array(sum_norm_array, copy=True),
        count_peak=np.array(count_array, copy=True),
        excluded=excluded,
        n_used=n_used,
        fit_slope=fit_slope,
        fit_intercept_deg=fit_intercept,
        classification_hint=classification,
        specular_rms_deg=specular_rms,
        yoneda_rms_deg=yoneda_rms,
        fixed_detector_rms_deg=fixed_detector_rms,
        fixed_qz_rms_inv_angstrom=fixed_qz_rms,
    )


__all__ = [
    "GIMapResult",
    "GIProfile",
    "GIProfilePeak",
    "GrazingIncidenceCoordinates",
    "GrazingIncidenceGeometry",
    "PeakTrackResult",
    "detector_to_gi_coordinates",
    "expected_gi_feature_positions",
    "find_alpha_profile_peak",
    "integrate_alpha_profile",
    "integrate_alpha_qy_map",
    "track_gi_peak_series",
]
