# Preprocessing Contract

This codebase uses measured public RF/communication data only for reportable results. The local fixture CSV files are software tests only and must not be described as research data.

## Source Intake

1. Discover official source pages with `scripts/discover_source_links.py`.
2. Create a size-aware plan with `scripts/plan_downloads.py`; review `data/manifests/download_plan.csv` before downloading.
3. Download only reviewed measured sample files. The planner excludes obvious supplementary/non-sample artifacts such as schematics, bills of materials, and manufacturing ZIP files.
4. Extract archives with `scripts/prepare_data.py --extract-archives` or manually when `.tar.zstd` support is unavailable.
5. Build per-source manifests with `scripts/prepare_data.py --fraction 0.05` for the paper protocol.

Use `--fraction 0.10` only for an explicitly named local exploratory manifest, for example `data/manifests/migou_mod_10pct_local.csv`. Do not merge 10% local manifests into the main `realrf_5pct.csv` paper manifest unless the experiment protocol is renamed and documented.

For the currently downloaded CAEZ Wi-Fi archive, create a measured local smoke subset with:

```bash
python scripts/extract_caez_local_smoke.py \
  --archive data/realrf_fm_l4_5pct/raw/caez/caez-wifi-indoor-Lshape.tar.gz \
  --out-dir data/realrf_fm_l4_5pct/raw/caez_local_smoke \
  --frames-per-group 10 \
  --max-groups 8

python scripts/prepare_data.py \
  --source caez \
  --input-dir data/realrf_fm_l4_5pct/raw/caez_local_smoke \
  --fraction 0.10 \
  --signal-length 128 \
  --cpu-only \
  --manifest-out data/manifests/caez_10pct_local_smoke.csv

python scripts/validate_data.py \
  --manifest data/manifests/caez_10pct_local_smoke.csv \
  --strict-measured-only \
  --require-splits train,val,test
```

For the downloaded DeepRFSoC pickle, do not point training directly at `deeprfsoc.pkl`. Convert the reviewed pickle into sampled NumPy shards and a manifest:

```bash
python scripts/convert_deeprfsoc_pickle.py \
  --pickle data/realrf_fm_l4_5pct/raw/deeprfsoc/deeprfsoc.pkl \
  --out-dir data/realrf_fm_l4_5pct/processed/deeprfsoc_5pct \
  --manifest-out data/manifests/deeprfsoc_5pct.csv \
  --fraction 0.05 \
  --signal-length 128 \
  --samples-per-shard 4096 \
  --overwrite \
  --cpu-only

python scripts/validate_data.py \
  --manifest data/manifests/deeprfsoc_5pct.csv \
  --strict-measured-only \
  --require-splits train,val,test
```

Use `--fraction 0.10` with distinct names such as `processed/deeprfsoc_10pct_local` and `deeprfsoc_10pct_local.csv` only for exploratory local/Lightning smoke runs.

## Manifest Rules

Each manifest row records source URL, license, split, label, file path, array key, offset, sample length, file SHA-256, measured/synthetic/generated flags, and JSON metadata. Validation rejects:

- missing files
- Git LFS pointer files
- hash mismatches when hash checking is enabled
- RadioML/RML, DeepMIMO, ray-traced, generated, simulated, or synthetic markers in strict measured-only mode
- manifests missing required train/val/test splits

Sampling is deterministic. `realrf_fm_l4_5pct.manifest.deterministic_sample` samples within `(source, split, label, leakage group)`, where leakage groups use `device`, `session`, `day`, and `location` metadata when present. If original splits are absent, `assign_splits` creates deterministic train/val/test splits while keeping leakage groups together.

## IQ Loading

`realrf_fm_l4_5pct.data.load_iq` supports `.npz`, `.npy`, HDF5, MATLAB `.mat`, SigMF, interleaved float32 binary, and two-column CSV IQ. DeepRFSoC pickle files must first be converted to `.npy` shards with `scripts/convert_deeprfsoc_pickle.py`. Every sample is converted to `float32` with shape `[2, signal_length]`:

- complex arrays become `[real, imag]`
- `[N, 2]` arrays are transposed to `[2, N]`
- short samples are zero padded
- long samples are truncated deterministically
- CAEZ `*_csi.csv` complex matrices are flattened into complex vectors, then converted to `[real, imag]`

The loader does not silently invent labels. It reads a known label key when present; otherwise labels come from path inference and must be reviewed in the manifest.

## Amplitude Normalization

Shape conversion is always applied. Amplitude normalization is controlled by `data.normalization` in each config:

- `none`: preserve loaded amplitude after shape conversion; used by `configs/local_smoke.yaml` so fixture tests remain transparent
- `per_sample_rms`: divide each two-channel IQ window by its RMS complex magnitude; used by L4 pretraining/classification configs
- `per_channel_zscore`: subtract channel mean and divide by channel standard deviation
- `per_sample_minmax`: min-max scale each channel to `[-1, 1]`

For reportable experiments, keep `per_sample_rms` unless a source already provides documented normalized vectors and an ablation explicitly compares normalization policies.

## Spectral View

The spectral branch is computed inside `realrf_fm_l4_5pct.model.RealRFFM` using `torch.stft` on complex IQ reconstructed from the two loaded channels. Config fields `spec_n_fft`, `spec_hop_length`, and `spec_patch` define the spectrogram resolution and patching. This means manifests store raw/array sample references; they do not need precomputed spectrogram files.
