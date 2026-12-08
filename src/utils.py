"""Shared utilities for paths, dataset loading, normalization, and I/O."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"


def resolve_output_dir(output_dir: str | Path | None) -> Path:
    """Resolve output directory relative to project root if not absolute."""
    if output_dir is None:
        return PROJECT_ROOT / "outputs"
    p = Path(output_dir)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def ensure_dir(path: Path) -> Path:
    """Create directory if it does not exist and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> Any:
    """Read UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Write UTF-8 JSON file cleanly."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
        f.write("\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL file into a list of dicts."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts to UTF-8 JSONL."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


_WS_RE = re.compile(r"\s+")


def normalize_audit_key(text: str) -> str:
    """Normalize text using Unicode NFKC, casefold, and collapsed whitespace."""
    norm = unicodedata.normalize("NFKC", text).casefold()
    return _WS_RE.sub(" ", norm).strip()


def load_local_dataset(dataset_dir: Path = DATASET_DIR) -> tuple[DatasetDict, dict[str, Any], dict[str, Any]]:
    """Load local HuggingFace dataset from disk alongside manifest and split metadata."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Direktori dataset tidak ditemukan: {dataset_dir}")

    ds = load_from_disk(str(dataset_dir))
    manifest_path = dataset_dir / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}

    split_infos: dict[str, Any] = {}
    for split_name in ds.keys():
        info_path = dataset_dir / split_name / "dataset_info.json"
        if info_path.exists():
            split_infos[split_name] = read_json(info_path)

    return ds, manifest, split_infos


def verify_dataset_contract(
    ds: DatasetDict,
    manifest: dict[str, Any],
    split_infos: dict[str, Any],
) -> dict[str, Any]:
    """Verify local dataset splits, columns, types, and row counts against manifest and metadata."""
    expected_splits = manifest.get("spec", {}).get("splits", ["train", "validation", "test"])
    actual_splits = list(ds.keys())
    if set(expected_splits) != set(actual_splits):
        raise ValueError(f"Split tidak cocok: expected={expected_splits}, actual={actual_splits}")

    expected_rows = manifest.get("rows", {})
    actual_rows = {s: len(ds[s]) for s in actual_splits}
    for s, count in expected_rows.items():
        if actual_rows.get(s) != count:
            raise ValueError(f"Jumlah baris split '{s}' tidak cocok: manifest={count}, actual={actual_rows.get(s)}")

    manifest_cols = manifest.get("spec", {}).get("columns", [])
    actual_cols = list(ds["train"].column_names)
    for col in manifest_cols:
        if col not in actual_cols:
            raise ValueError(f"Kolom '{col}' dari manifest tidak ditemukan pada dataset: {actual_cols}")

    label_feature = ds["train"].features["labels"].feature
    label_names = list(label_feature.names)

    split_meta_summary = {}
    for s, info in split_infos.items():
        info_rows = info.get("splits", {}).get(s, {}).get("num_examples")
        if info_rows is not None and info_rows != actual_rows[s]:
            raise ValueError(f"Jumlah baris metadata '{s}' ({info_rows}) != aktual ({actual_rows[s]})")
        split_meta_summary[s] = {
            "dataset_name": info.get("dataset_name"),
            "config_name": info.get("config_name"),
            "num_examples": info_rows,
            "features": list(info.get("features", {}).keys()),
        }

    return {
        "source_repo": manifest.get("spec", {}).get("repo", "google-research-datasets/go_emotions"),
        "config": manifest.get("spec", {}).get("config", "simplified"),
        "revision": manifest.get("revision", ""),
        "downloaded_at_utc": manifest.get("downloaded_at_utc", ""),
        "manifest_columns": manifest_cols,
        "actual_columns": actual_cols,
        "column_types": {k: str(v) for k, v in ds["train"].features.items()},
        "actual_rows": actual_rows,
        "num_labels": len(label_names),
        "label_names": label_names,
        "split_metadata": split_meta_summary,
    }


def get_environment_info() -> dict[str, Any]:
    """Collect Python version, OS, CPU, and device information."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "compute_device": "cpu",
    }


def compute_split_identity(assignments: list[dict[str, Any]], seed: int, subset_spec: dict[str, Any]) -> str:
    """Compute a deterministic hash identifying the split assignments and seed."""
    hasher = hashlib.sha256()
    hasher.update(json.dumps({"seed": seed, "subset": subset_spec}, sort_keys=True).encode("utf-8"))
    for row in assignments:
        line = f"{row['source_split']}:{row['row_index']}:{row['example_id']}:{row['role']}"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()[:16]
