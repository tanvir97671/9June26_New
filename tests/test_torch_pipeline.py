from __future__ import annotations

import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

from realrf_fm_l4_5pct.config import load_config


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


@unittest.skipUnless(torch_available(), "torch is not installed in this local runtime")
class TorchPipelineTests(unittest.TestCase):
    def test_model_forward_shapes(self) -> None:
        import torch

        from realrf_fm_l4_5pct.model import RealRFFM

        model = RealRFFM(
            signal_length=128,
            embed_dim=32,
            raw_patch_size=8,
            depth=1,
            num_heads=4,
            spec_n_fft=32,
            spec_hop_length=16,
            projection_dim=16,
            next_window_prediction=True,
        )
        out = model(torch.zeros(2, 2, 128))
        self.assertEqual(tuple(out.embedding.shape), (2, 32))
        self.assertTrue(out.loss.ndim == 0)

    def test_smoke_training_exports_required_files(self) -> None:
        from realrf_fm_l4_5pct.train_loop import run_training

        with tempfile.TemporaryDirectory() as tmp:
            cfg = copy.deepcopy(load_config("configs/local_smoke.yaml"))
            cfg["metrics"]["output_dir"] = tmp
            cfg["training"]["max_steps"] = 1
            run_dir = run_training(cfg)
            expected = [
                "metrics.csv",
                "metrics.jsonl",
                "summary.json",
                "manifest_validation.json",
                "environment_report.json",
                "gpu_profile.json",
                "config.resolved.yaml",
                "config_hash.json",
            ]
            for filename in expected:
                self.assertTrue((Path(run_dir) / filename).exists(), filename)


if __name__ == "__main__":
    unittest.main()
