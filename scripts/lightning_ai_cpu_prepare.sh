#!/usr/bin/env bash
set -euo pipefail

pip install -r requirements-realrf-l4-5pct.txt
python scripts/local_smoke_check.py --out runs/local_smoke_check.json --min-free-disk-gb 5

for source in migou_mod deeprfsoc caez; do
  python scripts/discover_source_links.py --source "$source" --out "data/manifests/${source}_source_links.json"
done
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

echo "Review data/manifests/download_plan.csv before running bash data/manifests/download_measured_sources.sh"
