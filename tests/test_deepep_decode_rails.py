import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/moe/deepep_rails.py"
decode_rail_env = runpy.run_path(str(MODULE))["decode_rail_env"]
PORTS = ",".join("mlx5_" + str(i) for i in range(8))


class DeepEPDecodeRailsTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"ROCSHMEM_ALLOWED_IBV_DEVICES": "mlx5_1"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        for ctx in (patch.object(Path, "is_file", return_value=True),
                    patch.object(Path, "read_text", return_value="4: ACTIVE")):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_explicit_override_is_scoped_to_buffer_options(self):
        self.assertEqual(
            decode_rail_env(PORTS),
            {"ROCSHMEM_ALLOWED_IBV_DEVICES": PORTS, "ROCSHMEM_GDA_RAIL_ONLY": "1"},
        )
        self.assertEqual(os.getenv("ROCSHMEM_ALLOWED_IBV_DEVICES"), "mlx5_1")
        self.assertNotIn("ROCSHMEM_GDA_RAIL_ONLY", os.environ)

    def test_invalid_devices(self):
        for spec in ("", "mlx5_0", PORTS.replace("mlx5_7", "mlx5_1"),
                     PORTS.replace("mlx5_0", ""), PORTS.replace("mlx5_0", "../test")):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                decode_rail_env(spec)

    def test_inactive_port(self):
        with patch.object(Path, "read_text", return_value="1: DOWN"):
            with self.assertRaises(ValueError):
                decode_rail_env(PORTS)

    def test_explicit_conflicts(self):
        for key, value in (("ROCSHMEM_DISABLE_IPC", "1"), ("ROCSHMEM_BACKEND", "ipc"),
                           ("ROCSHMEM_IPC_MNVL", "1"), ("ROCSHMEM_GDA_RAIL_ONLY", "0"),
                           ("DEEP_EP_NORMAL_MNVL", "1"), ("ROCSHMEM_TOPO_FILE_FORCE", "file")):
            with self.subTest(key=key), patch.dict(os.environ, {key: value}):
                with self.assertRaises(ValueError):
                    decode_rail_env(PORTS)
