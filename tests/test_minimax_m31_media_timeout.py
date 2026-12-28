from io import BytesIO
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hcu_sglang.models import minimax_m31_media_limits as media


class MediaTimeoutTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def test_original_modality_defaults(self):
        self.assertEqual(media._m31_media_timeout("image"), 3)
        self.assertEqual(media._m31_media_timeout("video"), 10)

    def test_global_timeout_fallback_remains_compatible(self):
        for value in ("0.5", "45", "600"):
            with self.subTest(value=value), patch.dict(os.environ, {"REQUEST_TIMEOUT": value}):
                self.assertEqual(media._m31_media_timeout("image"), float(value))
                self.assertEqual(media._m31_media_timeout("video"), float(value))

    def test_video_override_does_not_change_image_default(self):
        os.environ["HCU_PLUGIN_MINIMAX_M31_VIDEO_URL_TIMEOUT_SECONDS"] = "60"
        self.assertEqual(media._m31_media_timeout("video"), 60)
        self.assertEqual(media._m31_media_timeout("image"), 3)

    def test_overrides_are_independent_and_precede_global_timeout(self):
        os.environ.update(REQUEST_TIMEOUT="25",
                          HCU_PLUGIN_MINIMAX_M31_IMAGE_URL_TIMEOUT_SECONDS="5",
                          HCU_PLUGIN_MINIMAX_M31_VIDEO_URL_TIMEOUT_SECONDS="60")
        self.assertEqual(media._m31_media_timeout("image"), 5)
        self.assertEqual(media._m31_media_timeout("video"), 60)
        self.assertEqual(os.environ["REQUEST_TIMEOUT"], "25")

    def test_explicit_boundary_is_inclusive(self):
        for value in ("0.001", "300"):
            with self.subTest(value=value), patch.dict(os.environ, {
                    "HCU_PLUGIN_MINIMAX_M31_VIDEO_URL_TIMEOUT_SECONDS": value}):
                self.assertEqual(media._m31_media_timeout("video"), float(value))

    def test_invalid_explicit_timeouts_fail_before_download(self):
        for modality in ("image", "video"):
            for value in ("", "invalid", "0", "-1", "nan", "inf", "-inf", "300.001"):
                with self.subTest(modality=modality, value=value), patch.dict(os.environ, {
                        "HCU_PLUGIN_MINIMAX_M31_" + modality.upper() + "_URL_TIMEOUT_SECONDS": value}):
                    with patch.object(media, "_download") as download:
                        with self.assertRaises(ValueError):
                            media._write_source("https://allowed.test/media", BytesIO(),
                                                modality, SimpleNamespace())
                        download.assert_not_called()

    def test_invalid_global_timeout_is_rejected(self):
        for value in ("", "bad", "0", "-1", "nan", "inf"):
            with self.subTest(value=value), patch.dict(os.environ, {"REQUEST_TIMEOUT": value}):
                with self.assertRaises(ValueError):
                    media._m31_media_timeout("video")

    def test_unknown_modality_is_rejected(self):
        with self.assertRaises(ValueError):
            media._m31_media_timeout("audio")

    def test_write_source_passes_selected_budget_and_original_limit(self):
        os.environ["HCU_PLUGIN_MINIMAX_M31_VIDEO_URL_TIMEOUT_SECONDS"] = "60"
        for modality, expected in (("image", 3), ("video", 60)):
            with self.subTest(modality=modality), patch.object(media, "_download", return_value=7) as download:
                output = BytesIO()
                common = SimpleNamespace()
                self.assertEqual(media._write_source("https://allowed.test/media", output, modality, common), 7)
                download.assert_called_once_with("https://allowed.test/media", output,
                                                 media._LIMITS[modality], modality, expected, common)


if __name__ == "__main__":
    unittest.main()
