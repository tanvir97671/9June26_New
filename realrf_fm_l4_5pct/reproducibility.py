from __future__ import annotations

import hashlib
import json
import random
import subprocess
from pathlib import Path
from typing import Any


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_path(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def source_snapshot(
    root: str | Path = ".",
    include: tuple[str, ...] = ("realrf_fm_l4_5pct", "scripts", "configs", "paper", "docs", "README.md", "requirements-realrf-l4-5pct.txt"),
) -> dict[str, Any]:
    root_path = Path(root).resolve()
    files: list[dict[str, Any]] = []
    for item in include:
        path = root_path / item
        if not path.exists():
            continue
        paths = [path] if path.is_file() else sorted(child for child in path.rglob("*") if child.is_file())
        for child in paths:
            if "__pycache__" in child.parts or child.suffix == ".pyc":
                continue
            try:
                digest = sha256_path(child)
            except OSError:
                continue
            files.append(
                {
                    "path": str(child.relative_to(root_path)).replace("\\", "/"),
                    "bytes": child.stat().st_size,
                    "sha256": digest,
                }
            )
    aggregate = sha256_text(json.dumps(files, sort_keys=True))
    return {
        "root": str(root_path),
        "file_count": len(files),
        "aggregate_sha256": aggregate,
        "files": files,
        "git": git_snapshot(root_path),
    }


def git_snapshot(root: str | Path = ".") -> dict[str, Any]:
    root_path = Path(root)
    try:
        commit = _git(root_path, "rev-parse", "HEAD")
        status = _git(root_path, "status", "--short")
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    return {
        "available": True,
        "commit": commit.strip(),
        "dirty": bool(status.strip()),
        "status_short": status.splitlines(),
    }


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True)
    return result.stdout
