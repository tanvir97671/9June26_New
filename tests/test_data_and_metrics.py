from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from realrf_fm_l4_5pct.data import load_iq
from realrf_fm_l4_5pct.manifest import read_manifest
from realrf_fm_l4_5pct.metrics import MetricsWriter, classification_outputs, write_classification_files


class DataAndMetricsTests(unittest.TestCase):
    def test_csv_iq_loader_pads_to_signal_length(self) -> None:
        record = read_manifest("tests/fixtures/tiny_manifest.csv")[0]
        iq = load_iq(record, signal_length=16)
        self.assertEqual(tuple(iq.shape), (2, 16))
        self.assertAlmostEqual(float(iq[0, 1]), 0.1, places=6)

    def test_metrics_writer_exports_csv_jsonl_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            writer = MetricsWriter(tmp, tensorboard=False, wandb_mode=False)
            writer.log({"split": "train", "step": 1, "loss": 1.25})
            writer.summary({"ok": True})
            writer.close()
            self.assertTrue((Path(tmp) / "metrics.csv").exists())
            self.assertTrue((Path(tmp) / "metrics.jsonl").exists())
            self.assertEqual(json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))["ok"], True)

    def test_classification_report_and_confusion_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report, confusion = classification_outputs([0, 1, 1], [0, 0, 1], ["a", "b"])
            write_classification_files(tmp, report, confusion, ["a", "b"])
            self.assertAlmostEqual(report["accuracy"], 2 / 3)
            self.assertTrue((Path(tmp) / "classification_report.json").exists())
            self.assertTrue((Path(tmp) / "confusion_matrix.csv").exists())


if __name__ == "__main__":
    unittest.main()
