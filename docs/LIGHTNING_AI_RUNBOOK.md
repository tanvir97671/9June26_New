# Lightning AI Runbook

This workflow uses CPU for source discovery and manifest construction, then switches to a single NVIDIA L4 for training.

## CPU Studio

```bash
pip install -r requirements-realrf-l4-5pct.txt
python scripts/local_smoke_check.py --out runs/local_smoke_check.json --min-free-disk-gb 5
python scripts/discover_source_links.py --source migou_mod --out data/manifests/migou_mod_source_links.json
python scripts/discover_source_links.py --source deeprfsoc --out data/manifests/deeprfsoc_source_links.json
python scripts/discover_source_links.py --source caez --out data/manifests/caez_source_links.json
python scripts/discover_source_links.py --source aerpaw --follow-pages --max-follow-pages 20 --out data/manifests/aerpaw_source_links.json
python scripts/plan_downloads.py --report data/manifests/migou_mod_source_links.json --report data/manifests/deeprfsoc_source_links.json --report data/manifests/caez_source_links.json --report data/manifests/aerpaw_source_links.json --out-json data/manifests/download_plan.json --out-csv data/manifests/download_plan.csv --out-script data/manifests/download_measured_sources.sh --max-file-gb 50
```

Review `data/manifests/download_plan.csv`, then:

```bash
bash data/manifests/download_measured_sources.sh
python scripts/prepare_data.py --source migou_mod --input-dir data/realrf_fm_l4_5pct/raw/migou_mod --extract-archives --fraction 0.05 --cpu-only --manifest-out data/manifests/migou_mod_5pct.csv
python scripts/convert_deeprfsoc_pickle.py --pickle data/realrf_fm_l4_5pct/raw/deeprfsoc/deeprfsoc.pkl --out-dir data/realrf_fm_l4_5pct/processed/deeprfsoc_5pct --manifest-out data/manifests/deeprfsoc_5pct.csv --fraction 0.05 --signal-length 128 --samples-per-shard 4096 --overwrite --cpu-only
python scripts/prepare_data.py --source caez --input-dir data/realrf_fm_l4_5pct/raw/caez --extract-archives --fraction 0.05 --cpu-only --manifest-out data/manifests/caez_5pct.csv
python scripts/prepare_data.py --source aerpaw --input-dir data/realrf_fm_l4_5pct/raw/aerpaw --extract-archives --fraction 0.05 --cpu-only --manifest-out data/manifests/aerpaw_5pct.csv
python scripts/merge_manifests.py --manifest data/manifests/migou_mod_5pct.csv --manifest data/manifests/deeprfsoc_5pct.csv --manifest data/manifests/caez_5pct.csv --manifest data/manifests/aerpaw_5pct.csv --out data/manifests/realrf_5pct.csv --strict-measured-only
python scripts/validate_data.py --manifest data/manifests/realrf_5pct.csv --strict-measured-only --require-splits train,val,test
python scripts/summarize_manifest.py --manifest data/manifests/realrf_5pct.csv --out-dir runs/paper_tables
```

## L4 Studio

```bash
pip install -r requirements-realrf-l4-5pct.txt
python scripts/check_lightning_env.py --manifest data/manifests/realrf_5pct.csv --expect-gpu L4 --strict-measured-only --require-splits train,val,test --min-free-disk-gb 20
python scripts/train.py --config configs/lightning_l4_5pct_pretrain.yaml
python scripts/train.py --config configs/lightning_l4_5pct_classification.yaml
python scripts/summarize_runs.py --runs-dir runs --out-dir runs/paper_tables
```

`check_lightning_env.py --expect-gpu L4` rejects L40/L40S-class names so the pilot remains tied to the intended 24GB L4 budget.
