#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
import pickle
import random
import re
import sys
import warnings
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm_l4_5pct.manifest import assign_splits, ensure_validation_split, sha256_file, write_manifest
from realrf_fm_l4_5pct.schemas import SampleRecord
from realrf_fm_l4_5pct.sources import MEASURED_SOURCES


def convert_deeprfsoc_pickle(
    pickle_path: str | Path,
    out_dir: str | Path,
    manifest_out: str | Path,
    fraction: float = 0.05,
    seed: int = 2026,
    signal_length: int = 128,
    samples_per_shard: int = 4096,
    max_samples: int | None = None,
    overwrite: bool = False,
) -> list[SampleRecord]:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in the range (0, 1]")
    if samples_per_shard < 1:
        raise ValueError("samples_per_shard must be positive")

    import numpy as np

    source = MEASURED_SOURCES["deeprfsoc"]
    pickle_path = Path(pickle_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("deeprfsoc_shard_*.npy"))
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} already contains DeepRFSoC shards; rerun with --overwrite to replace them")
    if overwrite:
        for path in existing:
            path.unlink()

    with pickle_path.open("rb") as handle:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning, message=r"numpy\.core.*")
            payload = pickle.load(handle, encoding="latin1")
    if not isinstance(payload, dict):
        raise ValueError(f"Expected DeepRFSoC pickle to contain a dict, got {type(payload).__name__}")

    records: list[SampleRecord] = []
    buffer: list[Any] = []
    buffer_meta: list[dict[str, str]] = []
    shard_index = 0
    total_selected = 0

    def flush() -> None:
        nonlocal shard_index, buffer, buffer_meta
        if not buffer:
            return
        shard_path = out_dir / f"deeprfsoc_shard_{shard_index:05d}.npy"
        shard = np.stack(buffer, axis=0).astype("float32", copy=False)
        np.save(shard_path, shard)
        file_hash = sha256_file(shard_path)
        for offset, meta in enumerate(buffer_meta):
            label = meta["label"]
            sample_id = f"deeprfsoc:{_safe_token(label)}:snr{_safe_token(meta['snr'])}:orig{int(meta['original_index']):08d}"
            records.append(
                SampleRecord(
                    sample_id=sample_id,
                    source_dataset="deeprfsoc",
                    source_url=source.url,
                    license=source.license,
                    split="",
                    task=source.task,
                    label=label,
                    path=str(shard_path.resolve()),
                    format="npy",
                    array_key="",
                    label_key="",
                    offset=offset,
                    length=signal_length,
                    sha256=file_hash,
                    measured=True,
                    synthetic=False,
                    generated=False,
                    metadata={
                        "source_notes": source.notes,
                        "source_pickle": str(pickle_path.resolve()),
                        "original_key": meta["original_key"],
                        "original_index": meta["original_index"],
                        "snr": meta["snr"],
                    },
                )
            )
        shard_index += 1
        buffer = []
        buffer_meta = []

    for key in sorted(payload, key=lambda item: str(item)):
        label, snr = _label_snr_from_key(key)
        samples = _coerce_iq_samples(payload[key], signal_length)
        n_samples = int(samples.shape[0])
        if n_samples == 0:
            continue
        keep = max(1, math.ceil(n_samples * fraction))
        rng = random.Random(f"{seed}:deeprfsoc:{label}:{snr}:{n_samples}")
        selected = list(range(n_samples))
        rng.shuffle(selected)
        for original_index in sorted(selected[:keep]):
            if max_samples is not None and total_selected >= max_samples:
                break
            buffer.append(np.asarray(samples[original_index], dtype=np.float32))
            buffer_meta.append(
                {
                    "label": label,
                    "snr": snr,
                    "original_key": str(key),
                    "original_index": str(original_index),
                }
            )
            total_selected += 1
            if len(buffer) >= samples_per_shard:
                flush()
        if max_samples is not None and total_selected >= max_samples:
            break

    flush()
    if not records:
        raise ValueError(f"No samples were selected from {pickle_path}")
    records = assign_splits(records, seed)
    records = ensure_validation_split(records, seed)
    write_manifest(records, manifest_out)
    return records


def _coerce_iq_samples(value: Any, signal_length: int):
    import numpy as np

    arr = np.asarray(value)
    if arr.size == 0:
        return np.empty((0, 2, signal_length), dtype=np.float32)

    if np.iscomplexobj(arr):
        complex_samples = _coerce_complex_samples(arr, signal_length)
        return np.stack([complex_samples.real, complex_samples.imag], axis=1).astype("float32", copy=False)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim >= 3:
        if arr.shape[1] == 2:
            samples = arr[:, :, :]
        elif arr.shape[-1] == 2:
            samples = np.moveaxis(arr, -1, 1)
        elif arr.shape[0] == 2:
            samples = np.moveaxis(arr, 0, 1)
        else:
            samples = _coerce_flat_rows(arr.reshape(arr.shape[0], -1), signal_length)
            return samples.astype("float32", copy=False)
        return _fit_length(samples, signal_length)

    if arr.ndim == 2:
        return _coerce_float_matrix(arr, signal_length)

    flat = arr.reshape(-1)
    usable = (flat.size // (2 * signal_length)) * (2 * signal_length)
    if usable == 0:
        return np.empty((0, 2, signal_length), dtype=np.float32)
    return flat[:usable].reshape(-1, 2, signal_length).astype("float32", copy=False)


def _coerce_complex_samples(arr, signal_length: int):
    import numpy as np

    if arr.ndim >= 2 and arr.shape[-1] >= signal_length:
        return arr.reshape(-1, arr.shape[-1])[:, :signal_length]
    flat = arr.reshape(-1)
    usable = (flat.size // signal_length) * signal_length
    if usable == 0:
        return np.empty((0, signal_length), dtype=np.complex64)
    return flat[:usable].reshape(-1, signal_length)


def _coerce_float_matrix(arr, signal_length: int):
    import numpy as np

    if arr.shape[1] == 2 and arr.shape[0] >= signal_length:
        usable = (arr.shape[0] // signal_length) * signal_length
        return arr[:usable].reshape(-1, signal_length, 2).transpose(0, 2, 1).astype("float32", copy=False)
    if arr.shape[0] == 2 and arr.shape[1] >= signal_length:
        usable = (arr.shape[1] // signal_length) * signal_length
        return arr[:, :usable].reshape(2, -1, signal_length).transpose(1, 0, 2).astype("float32", copy=False)
    return _coerce_flat_rows(arr, signal_length).astype("float32", copy=False)


def _coerce_flat_rows(arr, signal_length: int):
    import numpy as np

    if arr.shape[1] < 2 * signal_length:
        padded = np.zeros((arr.shape[0], 2 * signal_length), dtype=np.float32)
        padded[:, : arr.shape[1]] = arr
        arr = padded
    return arr[:, : 2 * signal_length].reshape(arr.shape[0], 2, signal_length)


def _fit_length(samples, signal_length: int):
    import numpy as np

    if samples.shape[2] == signal_length:
        return samples.astype("float32", copy=False)
    if samples.shape[2] > signal_length:
        return samples[:, :, :signal_length].astype("float32", copy=False)
    padded = np.zeros((samples.shape[0], 2, signal_length), dtype=np.float32)
    padded[:, :, : samples.shape[2]] = samples
    return padded


def _label_snr_from_key(key: Any) -> tuple[str, str]:
    if isinstance(key, tuple):
        label = str(key[0]) if key else "unknown"
        snr = str(key[1]) if len(key) > 1 else ""
        return label, snr
    text = str(key)
    match = re.search(r"([A-Za-z0-9+-]+).*?(-?\d+(?:\.\d+)?)", text)
    if match:
        return match.group(1), match.group(2)
    return text, ""


def _safe_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9+-]+", "_", value).strip("_")
    return token or "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert DeepRFSoC deeprfsoc.pkl into sampled NumPy shards and a manifest.")
    parser.add_argument("--pickle", default="data/realrf_fm_l4_5pct/raw/deeprfsoc/deeprfsoc.pkl")
    parser.add_argument("--out-dir", default="data/realrf_fm_l4_5pct/processed/deeprfsoc_5pct")
    parser.add_argument("--manifest-out", default="data/manifests/deeprfsoc_5pct.csv")
    parser.add_argument("--fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--signal-length", type=int, default=128)
    parser.add_argument("--samples-per-shard", type=int, default=4096)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional global cap for quick local conversion tests.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cpu-only", action="store_true", help="Documented flag: this command never requires GPU.")
    args = parser.parse_args()

    records = convert_deeprfsoc_pickle(
        pickle_path=args.pickle,
        out_dir=args.out_dir,
        manifest_out=args.manifest_out,
        fraction=args.fraction,
        seed=args.seed,
        signal_length=args.signal_length,
        samples_per_shard=args.samples_per_shard,
        max_samples=args.max_samples,
        overwrite=args.overwrite,
    )
    print(f"Wrote {len(records)} DeepRFSoC records to {args.manifest_out}")


if __name__ == "__main__":
    main()
