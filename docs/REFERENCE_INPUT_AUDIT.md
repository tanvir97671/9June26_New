# Reference Input Audit

This audit records the local inputs reviewed while setting the measured-data preprocessing path. It distinguishes implementation references from datasets that are allowed in the RealRF-FM manifests.

## Inventoried Inputs

| Input | Type | Files | Bytes | Use in this codebase |
|---|---:|---:|---:|---|
| `FoundWSR-main/` | directory | 115 | 490397 | Model/pipeline reference only |
| `SpectrumFM-main/` | directory | 12 | 112102 | Masked reconstruction and next-slot pretraining reference |
| `WirelessContrastiveMaskedLearning-master/` | directory | 59 | 242732 | Complex channel matrix, masking, and contrastive-learning reference |
| `[2505.06256] SpectrumFM_ A Foundation Model for Intelligent Spectrum Management.html` | file | 1 | 280609 | SpectrumFM paper text |
| `[2505.06256] SpectrumFM_ A Foundation Model for Intelligent Spectrum Management_files/` | directory | 33 | 7200085 | Local paper assets only |
| `2505.09160v2.pdf` | file | 1 | 11904626 | ContraWiMAE paper |
| `9536_RF_MatID_Dataset_and_Benc.pdf` | file | 1 | 15662527 | RF-MatID paper |
| `16723_TS_DDAE_A_Novel_Temporal.pdf` | file | 1 | 1254191 | TS-DDAE paper |

The three reference code folders contain 186 files in total: 125 Python files, 21 YAML files, 12 Markdown files, 7 NPZ files, 6 `.gitkeep` files, 5 reStructuredText files, 2 text files, 2 `.gitignore` files, 1 notebook, 1 `.gitattributes`, 1 `requirements.in`, and 3 extensionless files.

## Preprocessing Conclusions

- The local FoundWSR reference is not a measured-data source for this project. Its dataset adapters and model examples primarily point to RML2016/RML2018/RML2022, HisarMod, RadChar, ICARUS, TechRec, and GNSS-style benchmark loaders. The RealRF-FM main manifest therefore keeps RadioML/RML, synthetic, generated, ray-traced, and simulation-only markers out through strict manifest validation.
- SpectrumFM is used as a method reference for IQ masked reconstruction, next-slot prediction, and multi-source normalization. Its local paper HTML explicitly mentions RML2018.01A, TechRec, and separately collected RF-generator/receiver signals. Because not all SpectrumFM datasets are measured/publicly reusable in this workspace, it is not treated as a direct dataset source.
- ContraWiMAE is used as a method reference for complex-valued wireless channel matrices, patch masking, reconstruction, and contrastive learning. Its repository expects NPZ files with a `channels` key of complex channel matrices. This influenced the CAEZ CSI path and the codebase support for complex arrays.
- TS-DDAE is used as a method reference for temporal-spectral denoising. This supports the codebase decision to keep raw IQ loading plus an internal STFT spectral branch rather than precomputing spectrogram files in manifests.
- RF-MatID is kept optional transfer/OOD only. It is RF measured data, but the task is material identification, not communication modulation or channel representation, and its non-commercial license is not appropriate for the main measured-source manifest.

## Dataset Handling Status

- CAEZ Wi-Fi was downloaded locally as a measured archive and sampled into a 10% local smoke manifest.
- DeepRFSoC was downloaded locally as the provider pickle and converted into 10% local NumPy shards plus a manifest.
- MIGOU-MOD discovery found a small supplementary ZIP locally, but the planner now excludes obvious supplementary/non-sample artifacts from executable download scripts.
- AERPAW remains planned-only in this workspace because direct file-stream probes were not usable locally and the available files are large; the runbook keeps it behind explicit plan review.

## Instructions Maintained

The authoritative preprocessing instructions are in `docs/PREPROCESSING.md`. Source policy and license notes are in `docs/DATASET_RUNBOOK.md`. Lightning execution steps are in `docs/LIGHTNING_AI_RUNBOOK.md`.
