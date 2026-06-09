from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceSpec:
    name: str
    url: str
    license: str
    measured: bool
    task: str
    notes: str
    download_urls: tuple[str, ...] = ()
    discovery_urls: tuple[str, ...] = ()


MEASURED_SOURCES: dict[str, SourceSpec] = {
    "migou_mod": SourceSpec(
        name="migou_mod",
        url="https://data.mendeley.com/datasets/fkwr8mzndr/1",
        license="CC BY 4.0",
        measured=True,
        task="modulation",
        notes="Over-the-air I/Q measurements for 11 modulation classes.",
        discovery_urls=(
            "https://data.mendeley.com/datasets/fkwr8mzndr/1",
            "http://elb105.com/migou/",
        ),
    ),
    "deeprfsoc": SourceSpec(
        name="deeprfsoc",
        url="https://pureportal.strath.ac.uk/en/datasets/deeprfsoc-dataset-for-modulation-classification/",
        license="Dataset DOI record; companion code repository BSD-3-Clause",
        measured=True,
        task="modulation",
        notes="RFSoC-transmitted and recorded I/Q samples for eight modulation classes; provider notes hardware capture and controlled channel impairments.",
        download_urls=(
            "https://huggingface.co/datasets/amaclellan/DeepRFSoC/resolve/main/deeprfsoc.pkl",
        ),
        discovery_urls=(
            "https://pureportal.strath.ac.uk/en/datasets/deeprfsoc-dataset-for-modulation-classification/",
            "https://github.com/axdy/rfsoc_quant_amc",
            "https://huggingface.co/datasets/amaclellan/DeepRFSoC",
        ),
    ),
    "caez": SourceSpec(
        name="caez",
        url="https://iip.ethz.ch/datasets/caez.html",
        license="CAEZ Dataset License v1.0",
        measured=True,
        task="channel_or_device",
        notes="Real-world 5G NR and Wi-Fi CSI measurements from ETH Zurich.",
        download_urls=(
            "https://iis-people.ee.ethz.ch/~caez/5g/caez_5g_indoor.tar.zstd",
            "https://iis-people.ee.ethz.ch/~caez/5g/caez_5g_outdoor.tar.zstd",
            "https://iis-people.ee.ethz.ch/~caez/5g/caez_5g_dev_class.tar.zstd",
            "https://iis-people.ee.ethz.ch/~caez/wifi/caez-wifi-indoor-Lshape.tar.gz",
        ),
        discovery_urls=(
            "https://iip.ethz.ch/datasets/caez.html",
            "https://iis-people.ee.ethz.ch/~caez/5g/csi_features/",
        ),
    ),
    "aerpaw": SourceSpec(
        name="aerpaw",
        url="https://datadryad.org/dataset/doi:10.5061/dryad.2z34tmpvv",
        license="CC0-1.0",
        measured=True,
        task="wireless_environment",
        notes="Measured UAV/RF I/Q recordings from the AERPAW platform, hosted on Dryad in SigMF format.",
        discovery_urls=(
            "https://aerpaw.org/dataset-type/i-q-dataset/",
            "https://aerpaw.org/experiments/datasets/",
            "https://aerpaw.org/dataset/uav-based-signal-data-collected-at-varying-altitudes-and-sampling-rates-for-wireless-communication-studies/",
            "https://datadryad.org/dataset/doi:10.5061/dryad.2z34tmpvv?public=true",
            "https://aerpaw.org/dataset/april-2022-lte-i-q-measurements-at-multiple-uav-heights/",
        ),
    ),
    "rf_matid": SourceSpec(
        name="rf_matid",
        url="https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi%3A10.21979%2FN9%2FZJ50DD",
        license="CC BY-NC 4.0",
        measured=True,
        task="material_id",
        notes="Optional transfer/OOD source: instrument-measured RF material identification with frequency/time-domain releases.",
        download_urls=(),
        discovery_urls=(
            "https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi%3A10.21979%2FN9%2FZJ50DD",
            "https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi%3A10.21979%2FN9%2FYLDFJM",
            "https://arxiv.org/abs/2601.20377",
        ),
    ),
}


DISALLOWED_MAIN_SOURCES = {
    "radioml",
    "rml2016",
    "rml2018",
    "rml2022",
    "hisarmod",
    "radchar",
    "deepmimo",
    "raymobtime",
    "raytracing",
    "ray_tracing",
    "simulation",
    "simulated",
    "synthetic",
    "generated",
}


def is_disallowed_source(name: str) -> bool:
    normalized = name.lower().replace("-", "").replace("_", "")
    return any(token.replace("_", "") in normalized for token in DISALLOWED_MAIN_SOURCES)
