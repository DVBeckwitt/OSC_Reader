import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK_SCRIPT = REPO_ROOT / "scripts" / "track_gi_series.py"


class GrazingIncidenceGeometryTests(unittest.TestCase):
    def test_geometry_documents_pixel_center_convention_and_validates_directions(self):
        from OSC_Reader.grazing_incidence import GrazingIncidenceGeometry

        geometry = GrazingIncidenceGeometry(
            pixel_size_mm=0.1,
            distance_mm=75.0,
            center_row_px=0.5,
            center_col_px=0.5,
            vertical_direction="up",
            horizontal_direction="right",
        )

        self.assertEqual(geometry.center_row_px, 0.5)

        with self.assertRaisesRegex(ValueError, "vertical_direction"):
            GrazingIncidenceGeometry(
                pixel_size_mm=0.1,
                distance_mm=75.0,
                center_row_px=0.5,
                center_col_px=0.5,
                vertical_direction="north",
            )

        with self.assertRaisesRegex(ValueError, "horizontal_direction"):
            GrazingIncidenceGeometry(
                pixel_size_mm=0.1,
                distance_mm=75.0,
                center_row_px=0.5,
                center_col_px=0.5,
                horizontal_direction="east",
            )

    def test_geometry_rejects_non_positive_scale_values(self):
        from OSC_Reader.grazing_incidence import GrazingIncidenceGeometry

        for field, value in (
            ("pixel_size_mm", 0.0),
            ("distance_mm", 0.0),
            ("wavelength_angstrom", 0.0),
            ("pixel_size_mm", np.nan),
            ("distance_mm", np.inf),
            ("wavelength_angstrom", -np.inf),
        ):
            kwargs = {
                "pixel_size_mm": 0.1,
                "distance_mm": 75.0,
                "center_row_px": 0.5,
                "center_col_px": 0.5,
                "wavelength_angstrom": 1.5406,
            }
            kwargs[field] = value
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, field):
                    GrazingIncidenceGeometry(**kwargs)

    def test_geometry_rejects_nonfinite_beam_center_values(self):
        from OSC_Reader.grazing_incidence import GrazingIncidenceGeometry

        for field, value in (
            ("center_row_px", np.nan),
            ("center_row_px", np.inf),
            ("center_col_px", np.nan),
            ("center_col_px", -np.inf),
        ):
            kwargs = {
                "pixel_size_mm": 0.1,
                "distance_mm": 75.0,
                "center_row_px": 0.5,
                "center_col_px": 0.5,
            }
            kwargs[field] = value
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, field):
                    GrazingIncidenceGeometry(**kwargs)


class GrazingIncidenceCoordinateTests(unittest.TestCase):
    def test_direct_beam_maps_to_negative_incident_angle_and_zero_qz(self):
        from OSC_Reader.grazing_incidence import (
            GrazingIncidenceGeometry,
            detector_to_gi_coordinates,
        )

        geometry = GrazingIncidenceGeometry(
            pixel_size_mm=0.1,
            distance_mm=75.0,
            center_row_px=1.5,
            center_col_px=1.5,
        )
        coords = detector_to_gi_coordinates((3, 3), geometry, incident_angle_deg=1.0)

        self.assertEqual(coords.alpha_f_deg.shape, (3, 3))
        self.assertAlmostEqual(coords.eta_deg[1, 1], 0.0, places=12)
        self.assertAlmostEqual(coords.alpha_f_deg[1, 1], -1.0, places=12)
        self.assertAlmostEqual(coords.qz_inv_angstrom[1, 1], 0.0, places=12)
        self.assertAlmostEqual(coords.qy_inv_angstrom[1, 1], 0.0, places=12)
        self.assertAlmostEqual(coords.q_parallel_abs_inv_angstrom[1, 1], 0.0, places=12)

    def test_pixel_center_convention_maps_selected_pixel_to_direct_beam(self):
        from OSC_Reader.grazing_incidence import (
            GrazingIncidenceGeometry,
            detector_to_gi_coordinates,
        )

        geometry = GrazingIncidenceGeometry(
            pixel_size_mm=0.1,
            distance_mm=75.0,
            center_row_px=10.5,
            center_col_px=20.5,
        )
        coords = detector_to_gi_coordinates((21, 41), geometry, incident_angle_deg=1.0)

        self.assertAlmostEqual(coords.alpha_f_deg[10, 20], -1.0, places=12)
        self.assertAlmostEqual(coords.qz_inv_angstrom[10, 20], 0.0, places=12)

    def test_known_exit_critical_line_maps_to_alpha_f(self):
        from OSC_Reader.grazing_incidence import (
            GrazingIncidenceGeometry,
            detector_to_gi_coordinates,
        )

        alpha_i = 1.0
        alpha_c = 0.321
        distance = 75.0
        pixel_size = 0.1
        eta = alpha_i + alpha_c
        vertical_mm = distance * math.tan(math.radians(eta))
        geometry = GrazingIncidenceGeometry(
            pixel_size_mm=pixel_size,
            distance_mm=distance,
            center_row_px=0.5 + vertical_mm / pixel_size,
            center_col_px=0.5,
        )

        coords = detector_to_gi_coordinates((1, 1), geometry, incident_angle_deg=alpha_i)

        self.assertAlmostEqual(coords.eta_deg[0, 0], eta, places=10)
        self.assertAlmostEqual(coords.alpha_f_deg[0, 0], alpha_c, places=10)

    def test_detector_coordinates_reject_nonfinite_incident_angle(self):
        from OSC_Reader.grazing_incidence import (
            GrazingIncidenceGeometry,
            detector_to_gi_coordinates,
        )

        geometry = GrazingIncidenceGeometry(
            pixel_size_mm=0.1,
            distance_mm=75.0,
            center_row_px=0.5,
            center_col_px=0.5,
        )

        with self.assertRaisesRegex(ValueError, "incident_angle_deg"):
            detector_to_gi_coordinates((1, 1), geometry, incident_angle_deg=np.nan)

    def test_horizontal_direction_flips_qy_but_not_q_parallel_abs(self):
        from OSC_Reader.grazing_incidence import (
            GrazingIncidenceGeometry,
            detector_to_gi_coordinates,
        )

        right_positive = GrazingIncidenceGeometry(
            pixel_size_mm=0.1,
            distance_mm=75.0,
            center_row_px=0.5,
            center_col_px=0.5,
            horizontal_direction="right",
        )
        left_positive = GrazingIncidenceGeometry(
            pixel_size_mm=0.1,
            distance_mm=75.0,
            center_row_px=0.5,
            center_col_px=0.5,
            horizontal_direction="left",
        )

        right_coords = detector_to_gi_coordinates((1, 2), right_positive, incident_angle_deg=1.0)
        left_coords = detector_to_gi_coordinates((1, 2), left_positive, incident_angle_deg=1.0)

        self.assertGreater(right_coords.qy_inv_angstrom[0, 1], 0.0)
        self.assertAlmostEqual(
            right_coords.qy_inv_angstrom[0, 1],
            -left_coords.qy_inv_angstrom[0, 1],
            places=12,
        )
        self.assertAlmostEqual(
            right_coords.q_parallel_abs_inv_angstrom[0, 1],
            left_coords.q_parallel_abs_inv_angstrom[0, 1],
            places=12,
        )

    def test_vertical_direction_flips_eta_sign_for_detector_offset(self):
        from OSC_Reader.grazing_incidence import (
            GrazingIncidenceGeometry,
            detector_to_gi_coordinates,
        )

        up_positive = GrazingIncidenceGeometry(
            pixel_size_mm=0.1,
            distance_mm=75.0,
            center_row_px=1.5,
            center_col_px=0.5,
            vertical_direction="up",
        )
        down_positive = GrazingIncidenceGeometry(
            pixel_size_mm=0.1,
            distance_mm=75.0,
            center_row_px=1.5,
            center_col_px=0.5,
            vertical_direction="down",
        )

        up_coords = detector_to_gi_coordinates((2, 1), up_positive, incident_angle_deg=0.0)
        down_coords = detector_to_gi_coordinates((2, 1), down_positive, incident_angle_deg=0.0)

        self.assertGreater(up_coords.eta_deg[0, 0], 0.0)
        self.assertAlmostEqual(up_coords.eta_deg[0, 0], -down_coords.eta_deg[0, 0], places=12)


class GrazingIncidenceExpectedLineTests(unittest.TestCase):
    def test_expected_feature_positions_report_alpha_f_and_eta(self):
        from OSC_Reader.grazing_incidence import expected_gi_feature_positions

        one_deg = expected_gi_feature_positions(
            incident_angle_deg=1.0,
            critical_angle_deg=0.321,
            distance_mm=75.0,
        )
        ten_deg = expected_gi_feature_positions(
            incident_angle_deg=10.0,
            critical_angle_deg=0.321,
            distance_mm=75.0,
        )

        self.assertAlmostEqual(one_deg["horizon"]["alpha_f_deg"], 0.0)
        self.assertAlmostEqual(one_deg["horizon"]["eta_deg"], 1.0)
        self.assertAlmostEqual(one_deg["exit_critical_yoneda"]["alpha_f_deg"], 0.321)
        self.assertAlmostEqual(one_deg["exit_critical_yoneda"]["eta_deg"], 1.321)
        self.assertAlmostEqual(one_deg["specular_reflection"]["alpha_f_deg"], 1.0)
        self.assertAlmostEqual(one_deg["specular_reflection"]["eta_deg"], 2.0)
        self.assertAlmostEqual(ten_deg["exit_critical_yoneda"]["eta_deg"], 10.321)
        self.assertAlmostEqual(ten_deg["specular_reflection"]["eta_deg"], 20.0)

    def test_expected_feature_positions_reject_nonfinite_angles(self):
        from OSC_Reader.grazing_incidence import expected_gi_feature_positions

        for kwargs in (
            {"incident_angle_deg": np.nan, "critical_angle_deg": 0.321},
            {"incident_angle_deg": 1.0, "critical_angle_deg": np.inf},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "angle_deg"):
                    expected_gi_feature_positions(
                        **kwargs,
                        distance_mm=75.0,
                    )

    def test_package_facade_lazily_exports_gi_api(self):
        import OSC_Reader

        self.assertIn("GrazingIncidenceGeometry", dir(OSC_Reader))
        geometry_class = OSC_Reader.GrazingIncidenceGeometry

        self.assertEqual(geometry_class.__name__, "GrazingIncidenceGeometry")


class GrazingIncidenceIntegrationTests(unittest.TestCase):
    @staticmethod
    def _coordinate_fixture():
        from OSC_Reader.grazing_incidence import GrazingIncidenceCoordinates

        return GrazingIncidenceCoordinates(
            eta_deg=np.array([[1.0, 1.1], [1.2, 1.3]], dtype=np.float64),
            alpha_f_deg=np.array([[0.0, 0.1], [0.2, 0.3]], dtype=np.float64),
            qz_inv_angstrom=np.array([[0.01, 0.02], [0.03, 0.04]], dtype=np.float64),
            qy_inv_angstrom=np.array([[-0.01, 0.01], [-0.02, 0.02]], dtype=np.float64),
            q_parallel_abs_inv_angstrom=np.array(
                [[0.01, 0.01], [0.02, 0.02]],
                dtype=np.float64,
            ),
        )

    def test_alpha_profile_preserves_raw_diagnostics_and_uses_nan_for_empty_bins(self):
        from OSC_Reader.grazing_incidence import integrate_alpha_profile

        image = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
        normalization = np.array([[2.0, 4.0], [0.0, 8.0]], dtype=np.float64)
        mask = np.array([[0, 1], [0, 0]], dtype=np.uint8)

        result = integrate_alpha_profile(
            image,
            self._coordinate_fixture(),
            alpha_f_bins=np.array([-0.05, 0.05, 0.25, 0.35], dtype=np.float64),
            normalization=normalization,
            mask=mask,
        )

        np.testing.assert_allclose(result.alpha_f_deg, np.array([0.0, 0.15, 0.3]))
        np.testing.assert_allclose(result.sum_signal, np.array([10.0, 0.0, 40.0]))
        np.testing.assert_allclose(result.sum_normalization, np.array([2.0, 0.0, 8.0]))
        np.testing.assert_allclose(result.count, np.array([1.0, 0.0, 1.0]))
        self.assertAlmostEqual(result.intensity[0], 5.0)
        self.assertTrue(np.isnan(result.intensity[1]))
        self.assertAlmostEqual(result.intensity[2], 5.0)

    def test_alpha_profile_q_parallel_filter_limits_support(self):
        from OSC_Reader.grazing_incidence import integrate_alpha_profile

        image = np.ones((2, 2), dtype=np.float64)

        result = integrate_alpha_profile(
            image,
            self._coordinate_fixture(),
            alpha_f_bins=np.array([-0.05, 0.35], dtype=np.float64),
            q_parallel_abs_max=0.015,
        )

        np.testing.assert_allclose(result.sum_signal, np.array([2.0]))
        np.testing.assert_allclose(result.sum_normalization, np.array([2.0]))
        np.testing.assert_allclose(result.count, np.array([2.0]))
        np.testing.assert_allclose(result.intensity, np.array([1.0]))

    def test_alpha_profile_rejects_shape_mismatch(self):
        from OSC_Reader.grazing_incidence import integrate_alpha_profile

        with self.assertRaisesRegex(ValueError, "coordinate maps"):
            integrate_alpha_profile(
                np.ones((3, 3), dtype=np.float64),
                self._coordinate_fixture(),
                alpha_f_bins=np.array([0.0, 1.0], dtype=np.float64),
            )

    def test_alpha_qy_map_preserves_raw_diagnostics_and_uses_nan_for_empty_bins(self):
        from OSC_Reader.grazing_incidence import integrate_alpha_qy_map

        image = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)

        result = integrate_alpha_qy_map(
            image,
            self._coordinate_fixture(),
            alpha_f_bins=np.array([-0.05, 0.15, 0.35], dtype=np.float64),
            qy_bins=np.array([-0.03, 0.0, 0.03, 0.06], dtype=np.float64),
        )

        self.assertEqual(result.intensity.shape, (2, 3))
        np.testing.assert_allclose(result.alpha_f_deg, np.array([0.05, 0.25]))
        np.testing.assert_allclose(result.qy_inv_angstrom, np.array([-0.015, 0.015, 0.045]))
        np.testing.assert_allclose(result.sum_signal[:, :2], np.array([[1.0, 2.0], [3.0, 4.0]]))
        np.testing.assert_allclose(result.sum_normalization[:, :2], np.ones((2, 2)))
        np.testing.assert_allclose(result.count[:, :2], np.ones((2, 2)))
        self.assertTrue(np.all(np.isnan(result.intensity[:, 2])))


class GrazingIncidencePeakTrackingTests(unittest.TestCase):
    def test_peak_finder_ignores_low_support_spike(self):
        from OSC_Reader.grazing_incidence import GIProfile, find_alpha_profile_peak

        profile = GIProfile(
            alpha_f_deg=np.array([0.1, 0.2], dtype=np.float64),
            intensity=np.array([100.0, 50.0], dtype=np.float64),
            sum_signal=np.array([100.0, 500.0], dtype=np.float64),
            sum_normalization=np.array([1.0, 10.0], dtype=np.float64),
            count=np.array([1.0, 10.0], dtype=np.float64),
        )

        peak = find_alpha_profile_peak(
            profile,
            incident_angle_deg=1.0,
            wavelength_angstrom=1.5406,
            min_count=5,
        )

        self.assertAlmostEqual(peak.alpha_f_peak_deg, 0.2)
        self.assertAlmostEqual(peak.eta_peak_deg, 1.2)
        self.assertAlmostEqual(peak.peak_height, 50.0)
        self.assertAlmostEqual(peak.sum_signal_peak, 500.0)
        self.assertAlmostEqual(peak.sum_normalization_peak, 10.0)
        self.assertAlmostEqual(peak.count_peak, 10.0)

    def test_peak_finder_raises_when_no_supported_peak_exists(self):
        from OSC_Reader.grazing_incidence import GIProfile, find_alpha_profile_peak

        profile = GIProfile(
            alpha_f_deg=np.array([0.1, 0.2], dtype=np.float64),
            intensity=np.array([np.nan, 20.0], dtype=np.float64),
            sum_signal=np.array([0.0, 20.0], dtype=np.float64),
            sum_normalization=np.array([0.0, 1.0], dtype=np.float64),
            count=np.array([0.0, 1.0], dtype=np.float64),
        )

        with self.assertRaisesRegex(ValueError, "No supported finite peak"):
            find_alpha_profile_peak(profile, incident_angle_deg=1.0, min_count=5)

    def test_peak_finder_rejects_invalid_support_thresholds(self):
        from OSC_Reader.grazing_incidence import GIProfile, find_alpha_profile_peak

        profile = GIProfile(
            alpha_f_deg=np.array([0.1], dtype=np.float64),
            intensity=np.array([20.0], dtype=np.float64),
            sum_signal=np.array([20.0], dtype=np.float64),
            sum_normalization=np.array([1.0], dtype=np.float64),
            count=np.array([1.0], dtype=np.float64),
        )

        for kwargs, message in (
            ({"min_count": -1}, "min_count"),
            ({"min_count": 4.9}, "min_count"),
            ({"min_sum_normalization": -1.0}, "min_sum_normalization"),
            ({"min_sum_normalization": np.nan}, "min_sum_normalization"),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex((TypeError, ValueError), message):
                    find_alpha_profile_peak(profile, incident_angle_deg=1.0, **kwargs)

    def test_peak_finder_rejects_nonfinite_incident_angle(self):
        from OSC_Reader.grazing_incidence import GIProfile, find_alpha_profile_peak

        profile = GIProfile(
            alpha_f_deg=np.array([0.1], dtype=np.float64),
            intensity=np.array([20.0], dtype=np.float64),
            sum_signal=np.array([20.0], dtype=np.float64),
            sum_normalization=np.array([1.0], dtype=np.float64),
            count=np.array([10.0], dtype=np.float64),
        )

        with self.assertRaisesRegex(ValueError, "incident_angle_deg"):
            find_alpha_profile_peak(profile, incident_angle_deg=np.nan)

    def test_track_series_excludes_missing_rows_from_residual_fits(self):
        from OSC_Reader.grazing_incidence import track_gi_peak_series

        result = track_gi_peak_series(
            alpha_i_deg=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            alpha_f_peak_deg=np.array([0.321, np.nan, 0.321, 0.321], dtype=np.float64),
            qz_peak_inv_angstrom=np.array([0.1, np.nan, 0.1, 0.1], dtype=np.float64),
            peak_height=np.array([10.0, np.nan, 12.0, 13.0], dtype=np.float64),
            sum_signal_peak=np.array([100.0, np.nan, 120.0, 130.0], dtype=np.float64),
            sum_normalization_peak=np.array([10.0, np.nan, 10.0, 10.0], dtype=np.float64),
            count_peak=np.array([10.0, np.nan, 10.0, 10.0], dtype=np.float64),
            critical_angle_deg=0.321,
        )

        self.assertEqual(result.n_used, 3)
        np.testing.assert_array_equal(result.excluded, np.array([False, True, False, False]))
        self.assertAlmostEqual(result.yoneda_rms_deg, 0.0, places=12)
        self.assertEqual(result.classification_hint, "exit_critical_yoneda")

    def test_track_series_excludes_rows_with_nonfinite_peak_diagnostics(self):
        from OSC_Reader.grazing_incidence import track_gi_peak_series

        result = track_gi_peak_series(
            alpha_i_deg=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            alpha_f_peak_deg=np.array([0.321, 0.321, 0.321, 0.321], dtype=np.float64),
            qz_peak_inv_angstrom=np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float64),
            peak_height=np.array([10.0, np.nan, 12.0, 13.0], dtype=np.float64),
            sum_signal_peak=np.array([100.0, 110.0, np.nan, 130.0], dtype=np.float64),
            sum_normalization_peak=np.array([10.0, 10.0, 10.0, np.nan], dtype=np.float64),
            count_peak=np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64),
            critical_angle_deg=0.321,
        )

        self.assertEqual(result.n_used, 1)
        np.testing.assert_array_equal(result.excluded, np.array([False, True, True, True]))
        self.assertEqual(result.classification_hint, "insufficient_finite_peaks")

    def test_synthetic_pbi2_yoneda_series_classifies_exit_critical(self):
        from OSC_Reader.grazing_incidence import track_gi_peak_series

        alpha_i = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0], dtype=np.float64)
        alpha_f = np.full(alpha_i.shape, 0.321, dtype=np.float64)

        result = track_gi_peak_series(
            alpha_i_deg=alpha_i,
            alpha_f_peak_deg=alpha_f,
            qz_peak_inv_angstrom=np.linspace(0.1, 0.2, alpha_i.size),
            peak_height=np.ones(alpha_i.shape),
            sum_signal_peak=np.ones(alpha_i.shape),
            sum_normalization_peak=np.ones(alpha_i.shape),
            count_peak=np.full(alpha_i.shape, 10.0),
            critical_angle_deg=0.321,
        )

        np.testing.assert_allclose(result.eta_peak_deg, alpha_i + 0.321)
        self.assertAlmostEqual(result.yoneda_rms_deg, 0.0, places=12)
        self.assertEqual(result.classification_hint, "exit_critical_yoneda")

    def test_synthetic_pbi2_specular_series_classifies_reflection(self):
        from OSC_Reader.grazing_incidence import track_gi_peak_series

        alpha_i = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0], dtype=np.float64)

        result = track_gi_peak_series(
            alpha_i_deg=alpha_i,
            alpha_f_peak_deg=alpha_i,
            qz_peak_inv_angstrom=np.linspace(0.1, 0.2, alpha_i.size),
            peak_height=np.ones(alpha_i.shape),
            sum_signal_peak=np.ones(alpha_i.shape),
            sum_normalization_peak=np.ones(alpha_i.shape),
            count_peak=np.full(alpha_i.shape, 10.0),
            critical_angle_deg=0.321,
        )

        np.testing.assert_allclose(result.eta_peak_deg, 2.0 * alpha_i)
        self.assertAlmostEqual(result.specular_rms_deg, 0.0, places=12)
        self.assertEqual(result.classification_hint, "specular_reflection")

    def test_track_series_can_classify_fixed_qz_when_qz_residual_wins(self):
        from OSC_Reader.grazing_incidence import track_gi_peak_series

        alpha_i = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

        result = track_gi_peak_series(
            alpha_i_deg=alpha_i,
            alpha_f_peak_deg=np.full(alpha_i.shape, 0.5, dtype=np.float64),
            qz_peak_inv_angstrom=np.full(alpha_i.shape, 0.123, dtype=np.float64),
            peak_height=np.ones(alpha_i.shape),
            sum_signal_peak=np.ones(alpha_i.shape),
            sum_normalization_peak=np.ones(alpha_i.shape),
            count_peak=np.full(alpha_i.shape, 10.0),
            critical_angle_deg=0.321,
            qz_tolerance_inv_angstrom=0.01,
        )

        self.assertAlmostEqual(result.fixed_qz_rms_inv_angstrom, 0.0, places=12)
        self.assertEqual(result.classification_hint, "fixed_qz")

    def test_track_series_returns_unknown_when_residuals_exceed_thresholds(self):
        from OSC_Reader.grazing_incidence import track_gi_peak_series

        alpha_i = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

        result = track_gi_peak_series(
            alpha_i_deg=alpha_i,
            alpha_f_peak_deg=np.array([3.0, 2.5, 4.1, 5.0], dtype=np.float64),
            qz_peak_inv_angstrom=np.array([0.1, 0.5, 1.2, 2.5], dtype=np.float64),
            peak_height=np.ones(alpha_i.shape),
            sum_signal_peak=np.ones(alpha_i.shape),
            sum_normalization_peak=np.ones(alpha_i.shape),
            count_peak=np.full(alpha_i.shape, 10.0),
            critical_angle_deg=0.321,
            classification_max_rms_deg=0.15,
            classification_max_qz_rms_inv_angstrom=0.01,
        )

        self.assertEqual(result.classification_hint, "unknown")

    def test_track_series_rejects_invalid_classification_thresholds(self):
        from OSC_Reader.grazing_incidence import track_gi_peak_series

        alpha_i = np.array([1.0, 2.0], dtype=np.float64)
        base_kwargs = {
            "alpha_i_deg": alpha_i,
            "alpha_f_peak_deg": np.array([0.321, 0.321], dtype=np.float64),
            "qz_peak_inv_angstrom": np.array([0.1, 0.1], dtype=np.float64),
            "peak_height": np.ones(alpha_i.shape),
            "sum_signal_peak": np.ones(alpha_i.shape),
            "sum_normalization_peak": np.ones(alpha_i.shape),
            "count_peak": np.full(alpha_i.shape, 10.0),
            "critical_angle_deg": 0.321,
        }

        for kwargs in (
            {"classification_max_rms_deg": 0.0},
            {"classification_max_rms_deg": np.nan},
            {"classification_max_qz_rms_inv_angstrom": 0.0},
            {"classification_max_qz_rms_inv_angstrom": np.nan},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "classification"):
                    track_gi_peak_series(**base_kwargs, **kwargs)

    def test_track_series_rejects_nonfinite_critical_angle(self):
        from OSC_Reader.grazing_incidence import track_gi_peak_series

        alpha_i = np.array([1.0, 2.0], dtype=np.float64)

        with self.assertRaisesRegex(ValueError, "critical_angle_deg"):
            track_gi_peak_series(
                alpha_i_deg=alpha_i,
                alpha_f_peak_deg=np.array([0.321, 0.321], dtype=np.float64),
                qz_peak_inv_angstrom=np.array([0.1, 0.1], dtype=np.float64),
                peak_height=np.ones(alpha_i.shape),
                sum_signal_peak=np.ones(alpha_i.shape),
                sum_normalization_peak=np.ones(alpha_i.shape),
                count_peak=np.full(alpha_i.shape, 10.0),
                critical_angle_deg=np.nan,
            )


class GrazingIncidenceCliTests(unittest.TestCase):
    @staticmethod
    def _run_missing_file_cli(
        tmp_path: Path,
        output_csv: Path,
        *,
        allow_empty_result: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        input_csv = tmp_path / "series.csv"
        with input_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "incident_angle_deg"])
            writer.writeheader()
            writer.writerow(
                {
                    "path": str(tmp_path / "missing.npy"),
                    "incident_angle_deg": "1",
                }
            )

        command = [
            sys.executable,
            str(TRACK_SCRIPT),
            "--input",
            str(input_csv),
            "--output",
            str(output_csv),
            "--pixel-size-mm",
            "0.1",
            "--distance-mm",
            "75.0",
            "--center-row-px",
            "0.5",
            "--center-col-px",
            "0.5",
            "--critical-angle-deg",
            "0.321",
        ]
        if allow_empty_result:
            command.append("--allow-empty-result")

        return subprocess.run(
            command,
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    def test_track_gi_series_cli_supports_npy_and_per_row_beam_center(self):
        pixel_size = 0.01
        distance = 75.0
        critical_angle = 0.321

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            rows = []
            for incident_angle in (1.0, 2.0):
                image_path = tmp_path / f"pbi2_{incident_angle:g}.npy"
                np.save(image_path, np.array([[100.0]], dtype=np.float64))
                eta = incident_angle + critical_angle
                vertical_mm = distance * math.tan(math.radians(eta))
                rows.append(
                    {
                        "path": image_path.name,
                        "incident_angle_deg": f"{incident_angle:g}",
                        "material": "PbI2",
                        "center_row_px": f"{0.5 + vertical_mm / pixel_size:.12f}",
                        "center_col_px": "0.5",
                    }
                )

            input_csv = tmp_path / "series.csv"
            output_csv = tmp_path / "out.csv"
            with input_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "path",
                        "incident_angle_deg",
                        "material",
                        "center_row_px",
                        "center_col_px",
                    ],
                )
                writer.writeheader()
                writer.writerows(rows)

            completed = subprocess.run(
                [
                    sys.executable,
                    str(TRACK_SCRIPT),
                    "--input",
                    str(input_csv),
                    "--output",
                    str(output_csv),
                    "--pixel-size-mm",
                    str(pixel_size),
                    "--distance-mm",
                    str(distance),
                    "--center-row-px",
                    "0.5",
                    "--center-col-px",
                    "0.5",
                    "--critical-angle-deg",
                    str(critical_angle),
                    "--alpha-f-min-deg",
                    "0.0",
                    "--alpha-f-max-deg",
                    "0.642",
                    "--alpha-f-bins",
                    "1",
                    "--min-count",
                    "1",
                ],
                cwd=REPO_ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            with output_csv.open(newline="", encoding="utf-8") as handle:
                output_rows = list(csv.DictReader(handle))

        self.assertEqual(len(output_rows), 2)
        self.assertEqual(output_rows[0]["classification_hint"], "exit_critical_yoneda")
        self.assertEqual(output_rows[0]["n_used"], "2")
        self.assertEqual(output_rows[0]["excluded"], "False")
        self.assertAlmostEqual(float(output_rows[0]["alpha_f_peak_deg"]), critical_angle)
        self.assertAlmostEqual(float(output_rows[0]["eta_peak_deg"]), 1.321)
        self.assertIn("yoneda_rms_deg", output_rows[0])
        self.assertIn("fixed_qz_rms_inv_angstrom", output_rows[0])

    def test_track_gi_series_cli_fails_when_no_rows_are_usable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            output_csv = tmp_path / "out.csv"
            completed = self._run_missing_file_cli(tmp_path, output_csv)

            self.assertEqual(completed.returncode, 2)
            self.assertIn("No usable peaks were found", completed.stderr)
            self.assertTrue(output_csv.exists())

    def test_track_gi_series_cli_allows_empty_result_with_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            output_csv = tmp_path / "out.csv"
            completed = self._run_missing_file_cli(
                tmp_path,
                output_csv,
                allow_empty_result=True,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            with output_csv.open(newline="", encoding="utf-8") as handle:
                output_rows = list(csv.DictReader(handle))

        self.assertEqual(output_rows[0]["excluded"], "True")
        self.assertEqual(output_rows[0]["n_used"], "0")


if __name__ == "__main__":
    unittest.main()
