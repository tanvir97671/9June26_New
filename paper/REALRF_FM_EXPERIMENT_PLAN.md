# RealRF-FM L4 5pct Experiment Plan

## Claim

RealRF-FM L4 5pct studies whether a compact dual-view RF foundation model can learn useful representations from measured public RF data under a reproducible 5% pilot budget and a single NVIDIA L4 GPU.

## Novelty

- Joint raw-IQ masked denoising reconstruction and spectrogram masked reconstruction.
- Cross-view contrastive alignment between IQ and spectral embeddings.
- Optional next-window prediction within measured RF windows.
- Deterministic measured-only 5% manifest protocol with file hashes, source licenses, split provenance, and leakage metadata.
- L4-specific profiling with automatic batch probing and local CSV/JSON/TensorBoard outputs.

## Main Experiments

1. Pretrain on merged `data/manifests/realrf_5pct.csv`.
2. Fine-tune/evaluate classification on the same measured-source splits.
3. Report per-source and pooled results separately.
4. Run RF-MatID only as optional transfer/OOD if compatible and clearly separated.

## Ablations

- IQ reconstruction only.
- Spectrogram reconstruction only.
- IQ + spectrogram without contrastive loss.
- IQ + spectrogram + contrastive loss.
- Full model with next-window prediction.
- Frozen backbone versus end-to-end fine-tuning.

## Tables

- Dataset protocol: source, license, task, labels/classes, files, 5% train/val/test counts, split policy.
- GPU profile: precision, actual batch, effective batch, peak VRAM, throughput.
- Pretraining: raw reconstruction loss, spectral reconstruction loss, contrastive loss, next-window loss.
- Classification: accuracy, macro-F1, per-class F1, confusion matrix path.
- Reproducibility: manifest hash, config hash, source snapshot hash, software versions.

## Commands

```bash
python scripts/summarize_manifest.py --manifest data/manifests/realrf_5pct.csv --out-dir runs/paper_tables
python scripts/train.py --config configs/lightning_l4_5pct_pretrain.yaml
python scripts/train.py --config configs/lightning_l4_5pct_classification.yaml
python scripts/summarize_runs.py --runs-dir runs --out-dir runs/paper_tables
```

## Limitations

All 5% results are pilot/limited-scale. Full-scale results, per-source hyperparameter sweeps, and independent held-out days/devices should be added before making broad state-of-the-art claims.
