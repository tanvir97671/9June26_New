from __future__ import annotations

import json
import pickle
import tempfile
import unittest
import csv
from pathlib import Path

from realrf_fm_l4_5pct.data import load_iq
from realrf_fm_l4_5pct.adapters import build_records_from_files
from realrf_fm_l4_5pct.manifest import read_manifest
from realrf_fm_l4_5pct.metrics import MetricsWriter, classification_outputs, write_classification_files
from scripts.convert_deeprfsoc_pickle import convert_deeprfsoc_pickle


class DataAndMetricsTests(unittest.TestCase):
    def test_csv_iq_loader_pads_to_signal_length(self) -> None:
        record = read_manifest("tests/fixtures/tiny_manifest.csv")[0]
        iq = load_iq(record, signal_length=16)
        self.assertEqual(tuple(iq.shape), (2, 16))
        self.assertAlmostEqual(float(iq[0, 1]), 0.1, places=6)

    def test_per_sample_rms_normalization_scales_complex_power(self) -> None:
        record = read_manifest("tests/fixtures/tiny_manifest.csv")[0]
        iq = load_iq(record, signal_length=16, normalization="per_sample_rms")
        power = (iq[0] ** 2 + iq[1] ** 2).mean()
        self.assertAlmostEqual(float(power), 1.0, places=5)

    def test_caez_complex_csi_csv_is_indexed_and_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame1_csi.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["0", "1", "2", "3"])
                writer.writerow(["(1+2j)", "(3+4j)", "(5+6j)", "(7+8j)"])
                writer.writerow(["(9+10j)", "(11+12j)", "(13+14j)", "(15+16j)"])
            metadata = Path(tmp) / "frame1_metadata.json"
            metadata.write_text('{"MCS": {"modulation": "16-QAM", "coding_rate": "1/2"}}', encoding="utf-8")
            records = build_records_from_files([path], "caez", signal_length=4)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0].format, "csv_complex_matrix")
            self.assertEqual(records[0].label, "16-QAM")
            iq = load_iq(records[0], signal_length=4)
            self.assertEqual(tuple(iq.shape), (2, 4))
            self.assertAlmostEqual(float(iq[0, 0]), 1.0)
            self.assertAlmostEqual(float(iq[1, 0]), 2.0)

    def test_deeprfsoc_pickle_converter_writes_loadable_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            import numpy as np

            root = Path(tmp)
            pickle_path = root / "deeprfsoc.pkl"
            payload = {
                ("BPSK", "-4"): np.arange(4 * 2 * 8, dtype=np.float32).reshape(4, 2, 8),
                ("QPSK", "0"): np.arange(3 * 8 * 2, dtype=np.float32).reshape(3, 8, 2),
            }
            with pickle_path.open("wb") as handle:
                pickle.dump(payload, handle)
            manifest_path = root / "deeprfsoc_50pct.csv"
            records = convert_deeprfsoc_pickle(
                pickle_path=pickle_path,
                out_dir=root / "processed",
                manifest_out=manifest_path,
                fraction=0.5,
                seed=7,
                signal_length=8,
                samples_per_shard=3,
            )
            self.assertEqual(len(records), 4)
            loaded = read_manifest(manifest_path)
            self.assertEqual({record.format for record in loaded}, {"npy"})
            self.assertEqual({record.label for record in loaded}, {"BPSK", "QPSK"})
            iq = load_iq(loaded[0], signal_length=8)
            self.assertEqual(tuple(iq.shape), (2, 8))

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
