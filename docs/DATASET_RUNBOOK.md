# Dataset Runbook

## Policy

Main results use only deterministic 5% subsets of public measured RF/communication datasets. The manifest must include source URL, license, file hash, split, label, offset, format, and measured/synthetic/generated flags. Validation rejects missing files, Git LFS pointers, hash mismatches, synthetic/generated markers, RadioML/RML, DeepMIMO, ray-traced, and simulation-only markers.

The exact preprocessing contract is maintained in `docs/PREPROCESSING.md`. The local paper/code reference audit is maintained in `docs/REFERENCE_INPUT_AUDIT.md`.

## Sources

| Source | Use | Source page | License note |
|---|---|---|---|
| MIGOU-MOD | Main modulation recognition | https://data.mendeley.com/datasets/fkwr8mzndr/1 | CC BY 4.0 |
| DeepRFSoC | Main modulation recognition if reviewed as hardware-recorded | https://pureportal.strath.ac.uk/en/datasets/deeprfsoc-dataset-for-modulation-classification/ and https://huggingface.co/datasets/amaclellan/DeepRFSoC | Dataset DOI record; Hugging Face dataset BSD-3-Clause |
| CAEZ 5G/Wi-Fi CSI | Main CSI/device/channel transfer tasks | https://iip.ethz.ch/datasets/caez.html | CAEZ Dataset License v1.0 |
| AERPAW I/Q | Main UAV/RF environment tasks | https://datadryad.org/dataset/doi:10.5061/dryad.2z34tmpvv and https://aerpaw.org/dataset-type/i-q-dataset/ | CC0-1.0 for the Dryad-hosted I/Q release |
| RF-MatID | Optional transfer/OOD only | https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi%3A10.21979%2FN9%2FZJ50DD | CC BY-NC 4.0 |

## CPU Phase

1. Run `scripts/discover_source_links.py` for each source.
2. Review JSON reports manually.
3. Run `scripts/plan_downloads.py` to produce a no-download CSV/JSON plan with provider file sizes where available.
4. Download only reviewed measured files.
5. Run `scripts/prepare_data.py --fraction 0.05` per source.
6. Merge with `scripts/merge_manifests.py --strict-measured-only`.
7. Validate with `scripts/validate_data.py --strict-measured-only --require-splits train,val,test`.

## Split And Sampling Rules

- Preserve original train/val/test splits when the file tree or metadata exposes them.
- Otherwise assign deterministic stratified splits.
- Sample 5% within source/split/label and, when metadata is available, session/device/day/location groups.
- A 10% manifest may be generated for local exploratory checks with `--fraction 0.10`, but it must use a distinct output name and is not part of the main paper protocol.
- The local measured smoke path uses a small CAEZ Wi-Fi CSI extraction via `scripts/extract_caez_local_smoke.py`, then `scripts/prepare_data.py --fraction 0.10`.
- Keep leakage groups in one split when deterministic splits are created.
- If grouping prevents all required splits, validation should fail rather than silently leaking groups.

## Notes

- AERPAW Dryad files are very large; the plan step is required before download.
- AERPAW GPS/RSS SigMF sidecar files are filtered out by filename and are not treated as IQ data.
- DeepRFSoC is included because the provider describes RFSoC-transmitted and recorded I/Q samples, but its controlled channel impairment notes should be discussed as a limitation.
- The provider README points DeepRFSoC downloads to `huggingface.co/datasets/amaclellan/DeepRFSoC`; the `deeprfsoc.pkl` file is about 2.74 GiB and must be converted with `scripts/convert_deeprfsoc_pickle.py` before training.
- CAEZ is CSI rather than raw two-channel IQ; compatible complex arrays can be used as a spectral/transfer task after adapter inspection.
