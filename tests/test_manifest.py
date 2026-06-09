from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from realrf_fm_l4_5pct.manifest import assign_splits, deterministic_sample, read_manifest, validate_manifest
from realrf_fm_l4_5pct.schemas import SampleRecord


class ManifestTests(unittest.TestCase):
    def test_fixture_manifest_validates(self) -> None:
        records = read_manifest("tests/fixtures/tiny_manifest.csv")
        errors, counts = validate_manifest(records, strict_measured_only=True, check_hashes=False, required_splits={"train", "val", "test"})
        self.assertEqual(errors, [])
        self.assertEqual(counts["total"], 6)

    def test_lfs_pointer_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pointer = Path(tmp) / "sample.sigmf-data"
            pointer.write_text("version https://git-lfs.github.com/spec/v1\n", encoding="utf-8")
            record = SampleRecord(
                sample_id="lfs",
                source_dataset="migou_mod",
                source_url="https://data.mendeley.com/datasets/fkwr8mzndr/1",
                license="CC BY 4.0",
                split="train",
                task="modulation",
                label="bpsk",
                path=str(pointer),
                format="sigmf",
            )
            errors, _ = validate_manifest([record], strict_measured_only=True, check_hashes=False)
            self.assertTrue(any("Git LFS pointer" in error for error in errors))

    def test_sampling_is_deterministic_and_grouped(self) -> None:
        records = [
            SampleRecord(
                sample_id=f"s{i}",
                source_dataset="migou_mod",
                source_url="u",
                license="l",
                split="train",
                task="modulation",
                label="a",
                path="tests/fixtures/tiny_iq.csv",
                format="csv_iq",
                metadata={"session": f"session_{i // 2}"},
            )
            for i in range(20)
        ]
        first = [record.sample_id for record in deterministic_sample(records, 0.05, 2026)]
        second = [record.sample_id for record in deterministic_sample(records, 0.05, 2026)]
        self.assertEqual(first, second)
        self.assertGreaterEqual(len(first), 1)

    def test_assign_splits_keeps_leakage_groups_together(self) -> None:
        records = []
        for idx in range(12):
            records.append(
                SampleRecord(
                    sample_id=f"s{idx}",
                    source_dataset="migou_mod",
                    source_url="u",
                    license="l",
                    split="",
                    task="modulation",
                    label="a",
                    path="tests/fixtures/tiny_iq.csv",
                    format="csv_iq",
                    metadata={"session": f"session_{idx // 3}"},
                )
            )
        assigned = assign_splits(records, 2026)
        by_session = {}
        for record in assigned:
            by_session.setdefault(record.metadata["session"], set()).add(record.split)
        self.assertTrue(all(len(splits) == 1 for splits in by_session.values()))


if __name__ == "__main__":
    unittest.main()
