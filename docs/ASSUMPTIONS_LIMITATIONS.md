# Assumptions And Limitations

- The 5% protocol is a pilot/limited-scale experiment. It is not a substitute for full-scale results.
- Main results must be regenerated from downloaded measured files; fixtures are only software checks.
- DeepRFSoC is treated as hardware-recorded measured RF, but its provider notes controlled/generated channel impairments. Discuss this explicitly.
- CAEZ is CSI rather than conventional two-channel raw IQ. It should be reported as CSI transfer/device/channel evaluation, not as raw IQ modulation recognition.
- Split leakage prevention depends on available metadata. When device/session/day/location metadata is absent, deterministic stratification is used but cannot prove physical isolation.
- The generic adapters cover common RF containers. Dataset-specific adapter review is still required before final paper claims.
- RF-MatID is optional OOD/transfer because it is material-identification RF data, not a communication modulation dataset, and is non-commercially licensed.
- Local laptop checks do not install or run the full GPU stack.
