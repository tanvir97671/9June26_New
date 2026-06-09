#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a small measured CAEZ Wi-Fi CSI subset for local smoke manifests.")
    parser.add_argument("--archive", default="data/realrf_fm_l4_5pct/raw/caez/caez-wifi-indoor-Lshape.tar.gz")
    parser.add_argument("--out-dir", default="data/realrf_fm_l4_5pct/raw/caez_local_smoke")
    parser.add_argument("--frames-per-group", type=int, default=10, help="CSI frames to extract per AP/take group.")
    parser.add_argument("--max-groups", type=int, default=8, help="Maximum AP/take groups to include.")
    args = parser.parse_args()

    if args.frames_per_group < 1:
        raise SystemExit("--frames-per-group must be >= 1")
    archive = Path(args.archive)
    if not archive.exists():
        raise SystemExit(f"Archive not found: {archive}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = select_members(archive, args.frames_per_group, args.max_groups)
    if not selected:
        raise SystemExit("No CAEZ CSI members found in archive")
    with tarfile.open(archive, "r:*") as handle:
        names = set(handle.getnames())
        for member in selected:
            if member in names:
                handle.extract(member, out_dir, filter="data")

    summary = {
        "archive": str(archive),
        "out_dir": str(out_dir),
        "frames_per_group": args.frames_per_group,
        "max_groups": args.max_groups,
        "selected_count": len(selected),
        "csi_count": sum(1 for item in selected if item.endswith("_csi.csv")),
        "metadata_count": sum(1 for item in selected if item.endswith("_metadata.json")),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


def select_members(archive: Path, frames_per_group: int, max_groups: int) -> list[str]:
    pattern = re.compile(r"^(caez-wifi-indoor-1)/(ap\d+)/(take\d+)/(frame\d+)_csi\.csv$")
    groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    with tarfile.open(archive, "r:*") as handle:
        for member in handle:
            match = pattern.match(member.name)
            if not match:
                continue
            _, ap, take, frame = match.groups()
            groups[(ap, take)].append((frame, member.name))

    selected: list[str] = ["caez-wifi-indoor-1/ap1/measurement_metadata.json"]
    for _, items in sorted(groups.items())[:max_groups]:
        for frame, csi_member in sorted(items)[:frames_per_group]:
            selected.append(csi_member)
            selected.append(csi_member.replace(f"{frame}_csi.csv", f"{frame}_metadata.json"))
    return selected


if __name__ == "__main__":
    sys.exit(main())
