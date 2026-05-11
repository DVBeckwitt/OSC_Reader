import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import tifffile

from OSC_Reader import image_import
from OSC_Reader.image_import import (
    get_detector_file_dialog_filter,
    load_detector_image,
    read_detector_image,
    supported_detector_extensions,
)


class DetectorImageImportTests(unittest.TestCase):
    def test_supported_extensions_are_unique_and_in_dialog_filter(self):
        extensions = supported_detector_extensions()

        self.assertEqual(len(extensions), len(set(extensions)))
        self.assertIn(".osc", extensions)
        self.assertIn(".tif", extensions)
        self.assertIn("*.osc", get_detector_file_dialog_filter())
        self.assertIn("*.tif", get_detector_file_dialog_filter())

    def test_load_tiff_returns_pixels_and_metadata(self):
        detector = np.arange(12, dtype=np.uint16).reshape(3, 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "detector.tif"
            tifffile.imwrite(image_path, detector)

            result = load_detector_image(image_path)

        np.testing.assert_array_equal(result.data, detector)
        self.assertEqual(result.path, str(image_path))
        self.assertEqual(result.loader_name, "fabio")
        self.assertEqual(result.frame_index, 0)
        self.assertEqual(result.frame_count, 1)
        self.assertIsNotNone(result.header)

    def test_read_detector_image_returns_pixel_array(self):
        detector = np.arange(6, dtype=np.uint16).reshape(2, 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "detector.tiff"
            tifffile.imwrite(image_path, detector)

            data = read_detector_image(image_path)

        np.testing.assert_array_equal(data, detector)

    def test_missing_detector_file_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "missing.tif"

            with self.assertRaises(FileNotFoundError):
                load_detector_image(missing_path)

    def test_load_tiff_rejects_out_of_range_frame_index(self):
        detector = np.arange(4, dtype=np.uint16).reshape(2, 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "detector.tif"
            tifffile.imwrite(image_path, detector)

            with self.assertRaises(IndexError):
                load_detector_image(image_path, frame_index=1)

    def test_native_osc_rejects_nonzero_frame_index_before_reading(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            osc_path = Path(tmpdir) / "placeholder.osc"
            osc_path.write_bytes(b"not a real osc file")

            with self.assertRaises(IndexError):
                load_detector_image(osc_path, frame_index=1)

    def test_normalize_detector_array_rejects_empty_or_non_2d_data(self):
        with self.assertRaises(ValueError):
            image_import._normalize_detector_array([], source="empty")

        with self.assertRaises(ValueError):
            image_import._normalize_detector_array(np.zeros((2, 2, 2)), source="cube")

    def test_missing_fabio_dependency_raises_targeted_import_error(self):
        real_import = __import__

        def import_without_fabio(name, *args, **kwargs):
            if name == "fabio":
                raise ImportError("no fabio")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=import_without_fabio):
            with self.assertRaisesRegex(ImportError, "FabIO is required"):
                image_import._import_fabio()


if __name__ == "__main__":
    unittest.main()
