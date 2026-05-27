"""Track grazing-incidence alpha_f peaks across an incident-angle series."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from OSC_Reader.grazing_incidence import (
    GrazingIncidenceGeometry,
    detector_to_gi_coordinates,
    find_alpha_profile_peak,
    integrate_alpha_profile,
    track_gi_peak_series,
)
from OSC_Reader.image_import import load_detector_image


OUTPUT_FIELDS = [
    "path",
    "material",
    "alpha_i_deg",
    "alpha_f_peak_deg",
    "eta_peak_deg",
    "qz_peak_inv_angstrom",
    "peak_height",
    "sum_signal_peak",
    "sum_normalization_peak",
    "count_peak",
    "excluded",
    "n_used",
    "fit_slope",
    "fit_intercept_deg",
    "classification_hint",
    "specular_rms_deg",
    "yoneda_rms_deg",
    "fixed_detector_rms_deg",
    "fixed_qz_rms_inv_angstrom",
    "error",
]


def _float_or_default(row: dict[str, str], key: str, default: float) -> float:
    value = row.get(key, "")
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def _format_float(value: float) -> str:
    value = float(value)
    if np.isfinite(value):
        return f"{value:.12g}"
    return "nan"


def _load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        image = np.load(path, allow_pickle=False)
    else:
        image = load_detector_image(path).data
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{path} did not load as a 2D detector image.")
    return array


def _read_series_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError("Input CSV contains no data rows.")
    for required in ("path", "incident_angle_deg"):
        if required not in (reader.fieldnames or []):
            raise ValueError(f"Input CSV must include a {required!r} column.")
    return rows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="CSV with path and incident_angle_deg.")
    parser.add_argument("--output", required=True, type=Path, help="Output tracking CSV path.")
    parser.add_argument("--pixel-size-mm", required=True, type=float)
    parser.add_argument("--distance-mm", required=True, type=float)
    parser.add_argument("--center-row-px", required=True, type=float)
    parser.add_argument("--center-col-px", required=True, type=float)
    parser.add_argument("--critical-angle-deg", required=True, type=float)
    parser.add_argument("--wavelength-angstrom", type=float, default=1.5406)
    parser.add_argument("--vertical-direction", choices=["up", "down"], default="up")
    parser.add_argument("--horizontal-direction", choices=["right", "left"], default="right")
    parser.add_argument("--alpha-f-min-deg", type=float, default=-1.0)
    parser.add_argument("--alpha-f-max-deg", type=float, default=12.0)
    parser.add_argument("--alpha-f-bins", type=int, default=2600)
    parser.add_argument("--q-parallel-abs-max", type=float)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--min-sum-normalization", type=float)
    parser.add_argument("--qz-tolerance-inv-angstrom", type=float, default=0.005)
    parser.add_argument(
        "--allow-empty-result",
        action="store_true",
        help="Return success even when no rows are usable.",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    rows = _read_series_csv(args.input)
    input_dir = args.input.resolve().parent
    if args.alpha_f_bins < 1:
        raise ValueError("--alpha-f-bins must be at least 1.")
    alpha_f_edges = np.linspace(
        float(args.alpha_f_min_deg),
        float(args.alpha_f_max_deg),
        int(args.alpha_f_bins) + 1,
        dtype=np.float64,
    )

    alpha_i_values: list[float] = []
    alpha_f_peaks: list[float] = []
    qz_peaks: list[float] = []
    peak_heights: list[float] = []
    sum_signal_peaks: list[float] = []
    sum_normalization_peaks: list[float] = []
    count_peaks: list[float] = []
    errors: list[str] = []

    for row in rows:
        incident_angle = float(row["incident_angle_deg"])
        alpha_i_values.append(incident_angle)
        try:
            image_path = Path(row["path"])
            if not image_path.is_absolute():
                image_path = input_dir / image_path
            image = _load_image(image_path)
            geometry = GrazingIncidenceGeometry(
                pixel_size_mm=float(args.pixel_size_mm),
                distance_mm=float(args.distance_mm),
                center_row_px=_float_or_default(row, "center_row_px", float(args.center_row_px)),
                center_col_px=_float_or_default(row, "center_col_px", float(args.center_col_px)),
                wavelength_angstrom=float(args.wavelength_angstrom),
                vertical_direction=args.vertical_direction,
                horizontal_direction=args.horizontal_direction,
            )
            coordinates = detector_to_gi_coordinates(
                image,
                geometry,
                incident_angle_deg=incident_angle,
            )
            profile = integrate_alpha_profile(
                image,
                coordinates,
                alpha_f_bins=alpha_f_edges,
                q_parallel_abs_max=args.q_parallel_abs_max,
            )
            peak = find_alpha_profile_peak(
                profile,
                incident_angle_deg=incident_angle,
                wavelength_angstrom=float(args.wavelength_angstrom),
                alpha_f_min_deg=float(args.alpha_f_min_deg),
                alpha_f_max_deg=float(args.alpha_f_max_deg),
                min_count=int(args.min_count),
                min_sum_normalization=args.min_sum_normalization,
            )
        except Exception as exc:  # Keep batch output auditable row-by-row.
            alpha_f_peaks.append(float("nan"))
            qz_peaks.append(float("nan"))
            peak_heights.append(float("nan"))
            sum_signal_peaks.append(float("nan"))
            sum_normalization_peaks.append(float("nan"))
            count_peaks.append(float("nan"))
            errors.append(str(exc))
        else:
            alpha_f_peaks.append(peak.alpha_f_peak_deg)
            qz_peaks.append(peak.qz_peak_inv_angstrom)
            peak_heights.append(peak.peak_height)
            sum_signal_peaks.append(peak.sum_signal_peak)
            sum_normalization_peaks.append(peak.sum_normalization_peak)
            count_peaks.append(peak.count_peak)
            errors.append("")

    track = track_gi_peak_series(
        alpha_i_deg=np.asarray(alpha_i_values, dtype=np.float64),
        alpha_f_peak_deg=np.asarray(alpha_f_peaks, dtype=np.float64),
        qz_peak_inv_angstrom=np.asarray(qz_peaks, dtype=np.float64),
        peak_height=np.asarray(peak_heights, dtype=np.float64),
        sum_signal_peak=np.asarray(sum_signal_peaks, dtype=np.float64),
        sum_normalization_peak=np.asarray(sum_normalization_peaks, dtype=np.float64),
        count_peak=np.asarray(count_peaks, dtype=np.float64),
        critical_angle_deg=float(args.critical_angle_deg),
        qz_tolerance_inv_angstrom=float(args.qz_tolerance_inv_angstrom),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(
                {
                    "path": row["path"],
                    "material": row.get("material", ""),
                    "alpha_i_deg": _format_float(track.alpha_i_deg[index]),
                    "alpha_f_peak_deg": _format_float(track.alpha_f_peak_deg[index]),
                    "eta_peak_deg": _format_float(track.eta_peak_deg[index]),
                    "qz_peak_inv_angstrom": _format_float(track.qz_peak_inv_angstrom[index]),
                    "peak_height": _format_float(track.peak_height[index]),
                    "sum_signal_peak": _format_float(track.sum_signal_peak[index]),
                    "sum_normalization_peak": _format_float(
                        track.sum_normalization_peak[index]
                    ),
                    "count_peak": _format_float(track.count_peak[index]),
                    "excluded": str(bool(track.excluded[index])),
                    "n_used": str(track.n_used),
                    "fit_slope": _format_float(track.fit_slope),
                    "fit_intercept_deg": _format_float(track.fit_intercept_deg),
                    "classification_hint": track.classification_hint,
                    "specular_rms_deg": _format_float(track.specular_rms_deg),
                    "yoneda_rms_deg": _format_float(track.yoneda_rms_deg),
                    "fixed_detector_rms_deg": _format_float(track.fixed_detector_rms_deg),
                    "fixed_qz_rms_inv_angstrom": _format_float(
                        track.fixed_qz_rms_inv_angstrom
                    ),
                    "error": errors[index],
                }
            )
    if track.n_used == 0 and not args.allow_empty_result:
        print(
            "No usable peaks were found; refusing to classify an empty series. "
            "Use --allow-empty-result to write an all-NaN diagnostic table.",
            file=sys.stderr,
        )
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
