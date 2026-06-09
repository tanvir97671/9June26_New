# RealRF-FM L4 5pct

Measured-data-only RF representation learning pipeline for a deterministic 5% pilot subset of public RF/communication datasets. The codebase combines:

- raw IQ masked denoising reconstruction
- STFT/spectrogram-view masked reconstruction
- cross-view IQ-to-spectrum contrastive learning
- optional next-window prediction
- downstream classification and transfer evaluation

The main protocol excludes RadioML/RML2016/RML2018/RML2022, DeepMIMO, ray-traced data, generated data, and purely synthetic data. Test fixtures under `tests/fixtures` are fake wiring data only and must never be reported as research results.

Preprocessing is defined in `docs/PREPROCESSING.md`. The paper protocol uses deterministic 5% manifests; 10% manifests are allowed only for explicitly named local exploratory checks and must not replace `data/manifests/realrf_5pct.csv`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-realrf-l4-5pct.txt
```

On this Windows laptop, `python` currently resolves to the Microsoft Store alias. Use a real Python install, a venv, or Lightning AI for training.

## Local Smoke Check

No download, no large data, no training:

```bash
python scripts/local_smoke_check.py --out runs/local_smoke_check.json --min-free-disk-gb 5
python -m unittest discover -s tests -v
```

Torch-dependent tests skip if `torch` is not installed.

For a measured-data smoke manifest after downloading the CAEZ Wi-Fi archive, see `docs/PREPROCESSING.md` and generate `data/manifests/caez_10pct_local_smoke.csv`. This is a local exploratory artifact, not the paper manifest.

```bash
python scripts/train.py --config configs/local_measured_smoke.yaml
```

For the downloaded DeepRFSoC pickle, `scripts/convert_deeprfsoc_pickle.py` creates `data/manifests/deeprfsoc_10pct_local.csv` and NumPy shards under `data/realrf_fm_l4_5pct/processed/deeprfsoc_10pct_local`; run it with:

```bash
python scripts/train.py --config configs/local_deeprfsoc_10pct.yaml
```

## CPU Dataset Phase

Discover official source links and create a no-download plan:

```bash
python scripts/discover_source_links.py --source migou_mod --out data/manifests/migou_mod_source_links.json
python scripts/discover_source_links.py --source deeprfsoc --out data/manifests/deeprfsoc_source_links.json
python scripts/discover_source_links.py --source caez --out data/manifests/caez_source_links.json
python scripts/discover_source_links.py --source aerpaw --follow-pages --max-follow-pages 20 --out data/manifests/aerpaw_source_links.json

python scripts/plan_downloads.py \
  --report data/manifests/migou_mod_source_links.json \
  --report data/manifests/deeprfsoc_source_links.json \
  --report data/manifests/caez_source_links.json \
  --report data/manifests/aerpaw_source_links.json \
  --out-json data/manifests/download_plan.json \
  --out-csv data/manifests/download_plan.csv \
  --out-script data/manifests/download_measured_sources.sh \
  --max-file-gb 50
```

Review `download_plan.csv`, then download only measured files:

```bash
bash data/manifests/download_measured_sources.sh
```

Build 5% per-source manifests and merge:

```bash
python scripts/prepare_data.py --source migou_mod --input-dir data/realrf_fm_l4_5pct/raw/migou_mod --extract-archives --fraction 0.05 --cpu-only --manifest-out data/manifests/migou_mod_5pct.csv
python scripts/convert_deeprfsoc_pickle.py --pickle data/realrf_fm_l4_5pct/raw/deeprfsoc/deeprfsoc.pkl --out-dir data/realrf_fm_l4_5pct/processed/deeprfsoc_5pct --manifest-out data/manifests/deeprfsoc_5pct.csv --fraction 0.05 --signal-length 128 --samples-per-shard 4096 --overwrite --cpu-only
python scripts/prepare_data.py --source caez --input-dir data/realrf_fm_l4_5pct/raw/caez --extract-archives --fraction 0.05 --cpu-only --manifest-out data/manifests/caez_5pct.csv
python scripts/prepare_data.py --source aerpaw --input-dir data/realrf_fm_l4_5pct/raw/aerpaw --extract-archives --fraction 0.05 --cpu-only --manifest-out data/manifests/aerpaw_5pct.csv

python scripts/merge_manifests.py \
  --manifest data/manifests/migou_mod_5pct.csv \
  --manifest data/manifests/deeprfsoc_5pct.csv \
  --manifest data/manifests/caez_5pct.csv \
  --manifest data/manifests/aerpaw_5pct.csv \
  --out data/manifests/realrf_5pct.csv \
  --strict-measured-only

python scripts/validate_data.py --manifest data/manifests/realrf_5pct.csv --strict-measured-only --require-splits train,val,test
python scripts/summarize_manifest.py --manifest data/manifests/realrf_5pct.csv --out-dir runs/paper_tables
```

RF-MatID is supported only as an optional transfer/OOD task:

```bash
python scripts/discover_source_links.py --source rf_matid --out data/manifests/rf_matid_source_links.json
```

## L4 GPU Phase

Use one NVIDIA L4, not L40S:

```bash
python scripts/check_lightning_env.py \
  --manifest data/manifests/realrf_5pct.csv \
  --expect-gpu L4 \
  --strict-measured-only \
  --require-splits train,val,test \
  --min-free-disk-gb 20

python scripts/train.py --config configs/lightning_l4_5pct_pretrain.yaml
python scripts/train.py --config configs/lightning_l4_5pct_classification.yaml
python scripts/summarize_runs.py --runs-dir runs --out-dir runs/paper_tables
```

Each run exports `metrics.csv`, `metrics.jsonl`, `summary.json`, `classification_report.json`, `confusion_matrix.csv`, `manifest_validation.json`, `environment_report.json`, `gpu_profile.json`, `config.resolved.yaml`, config hash, manifest hash, and source snapshot files.

## Key References

See `docs/DATASET_RUNBOOK.md` for source pages and license notes, `docs/REFERENCE_INPUT_AUDIT.md` for the local reference-folder audit, and `paper/realrf_fm_l4_5pct_ieee.tex` for the IEEE scaffold. Current source pages verified include MIGOU-MOD, DeepRFSoC, CAEZ, AERPAW/Dryad, and RF-MatID.
"# 9June26_New" 
