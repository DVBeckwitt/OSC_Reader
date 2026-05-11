import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from OSC_Reader.OSC_Viewer import OSCViewerWindow, QtWidgets


class ViewerSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = None
        if QtWidgets is not None:
            cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        cache_write_patch = mock.patch("OSC_Reader.OSC_Viewer._write_viewer_cache")
        cache_write_patch.start()
        self.addCleanup(cache_write_patch.stop)

    def _process_until(self, predicate, *, timeout_seconds=5.0):
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            self._app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        self.fail("Timed out waiting for viewer smoke-test condition.")

    @unittest.skipIf(QtWidgets is None, "Qt viewer stack unavailable")
    def test_viewer_loads_temporary_tiff_in_offscreen_mode(self):
        detector = np.arange(12, dtype=np.uint16).reshape(3, 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "viewer-smoke.tif"
            tifffile.imwrite(image_path, detector)

            viewer = OSCViewerWindow(filename=None)
            try:
                viewer.load_file(str(image_path))
                self._process_until(lambda: not viewer._loading and viewer.detector_data is not None)

                self.assertEqual(viewer.filename, str(image_path))
                self.assertEqual(viewer.current_view_mode, "detector")
                np.testing.assert_array_equal(viewer.detector_data, detector)
                np.testing.assert_array_equal(viewer.data, detector)
                self.assertEqual(viewer.radial_bins_spin.value(), detector.shape[1])
                self.assertEqual(viewer.azimuth_bins_spin.value(), detector.shape[0])
                self.assertEqual(viewer.status_view_label.text(), "View: Detector")
            finally:
                viewer.close()
                self._app.processEvents()


if __name__ == "__main__":
    unittest.main()
