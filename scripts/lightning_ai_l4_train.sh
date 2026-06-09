#!/usr/bin/env bash
set -euo pipefail

MANIFEST="${1:-data/manifests/realrf_5pct.csv}"

python scripts/check_lightning_env.py \
  --manifest "$MANIFEST" \
  --expect-gpu L4 \
  --strict-measured-only \
  --require-splits train,val,test \
  --min-free-disk-gb 20

python scripts/summarize_manifest.py --manifest "$MANIFEST" --out-dir runs/paper_tables
python scripts/train.py --config configs/lightning_l4_5pct_pretrain.yaml
python scripts/train.py --config configs/lightning_l4_5pct_classification.yaml
python scripts/summarize_runs.py --runs-dir runs --out-dir runs/paper_tables
