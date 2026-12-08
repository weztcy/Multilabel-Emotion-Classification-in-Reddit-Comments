"""Stage `prepare`: dataset verification, audit, leakage filtering, and split assignments."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.utils import (
    DATASET_DIR,
    compute_split_identity,
    ensure_dir,
    get_environment_info,
    load_local_dataset,
    normalize_audit_key,
    read_json,
    read_jsonl,
    verify_dataset_contract,
    write_json,
    write_jsonl,
)

SMOKE_DEFAULTS = {
    "train": 1000,
    "validation": 300,
    "test": 300,
}


def _compute_split_stats(
    rows: list[dict[str, Any]],
    label_names: list[str],
) -> dict[str, Any]:
    """Compute label frequencies, label-count distribution, co-occurrence, and neutral combos."""
    num_labels = len(label_names)
    neutral_idx = label_names.index("neutral")
    label_counts = [0] * num_labels
    labels_per_comment: Counter[int] = Counter()
    cooccurrence = [[0] * num_labels for _ in range(num_labels)]
    neutral_combos: Counter[str] = Counter()
    neutral_only = 0
    neutral_with_other = 0

    for row in rows:
        lbls = sorted(set(row["labels"]))
        labels_per_comment[len(lbls)] += 1
        for l in lbls:
            label_counts[l] += 1
        for i in range(len(lbls)):
            li = lbls[i]
            cooccurrence[li][li] += 1
            for j in range(i + 1, len(lbls)):
                lj = lbls[j]
                cooccurrence[li][lj] += 1
                cooccurrence[lj][li] += 1
        if neutral_idx in lbls:
            if len(lbls) == 1:
                neutral_only += 1
            else:
                neutral_with_other += 1
                combo_key = "+".join(label_names[l] for l in lbls)
                neutral_combos[combo_key] += 1

    return {
        "num_rows": len(rows),
        "single_label_rows": labels_per_comment.get(1, 0),
        "multi_label_rows": sum(v for k, v in labels_per_comment.items() if k > 1),
        "labels_per_comment": {str(k): v for k, v in sorted(labels_per_comment.items())},
        "label_frequencies": {label_names[i]: label_counts[i] for i in range(num_labels)},
        "cooccurrence_matrix": cooccurrence,
        "neutral_stats": {
            "total_neutral": label_counts[neutral_idx],
            "neutral_only": neutral_only,
            "neutral_with_other_labels": neutral_with_other,
            "top_neutral_combinations": [
                {"combination": k, "count": v} for k, v in neutral_combos.most_common(15)
            ],
        },
    }


def _audit_raw_split(
    split_rows: Any,
    label_names: list[str],
    split_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Inspect a raw dataset split for quality anomalies and build normalized records."""
    num_labels = len(label_names)
    empty_comments = 0
    empty_targets = 0
    oov_labels = 0
    repeated_target_labels = 0
    seen_ids: set[str] = set()
    duplicate_ids = 0
    records: list[dict[str, Any]] = []

    for idx, item in enumerate(split_rows):
        text = item["text"] if item["text"] is not None else ""
        raw_labels = list(item["labels"]) if item["labels"] is not None else []
        raw_id = item.get("id")
        example_id = str(raw_id) if raw_id is not None and str(raw_id).strip() != "" else f"{split_name}_{idx}"

        if example_id in seen_ids:
            duplicate_ids += 1
        seen_ids.add(example_id)

        is_empty_text = text.strip() == ""
        is_empty_target = len(raw_labels) == 0
        has_oov = any(not isinstance(l, int) or l < 0 or l >= num_labels for l in raw_labels)
        has_repeated_label = len(raw_labels) != len(set(raw_labels))

        if is_empty_text:
            empty_comments += 1
        if is_empty_target:
            empty_targets += 1
        if has_oov:
            oov_labels += 1
        if has_repeated_label:
            repeated_target_labels += 1

        clean_labels = sorted(set(l for l in raw_labels if isinstance(l, int) and 0 <= l < num_labels))
        audit_key = normalize_audit_key(text)

        records.append(
            {
                "source_split": split_name,
                "row_index": idx,
                "example_id": example_id,
                "text": text,
                "audit_key": audit_key,
                "labels": clean_labels,
                "invalid_reason": (
                    "empty_text"
                    if is_empty_text
                    else ("empty_target" if is_empty_target else ("oov_label" if has_oov else None))
                ),
            }
        )

    audit = {
        "raw_rows": len(records),
        "empty_comments": empty_comments,
        "empty_targets": empty_targets,
        "oov_label_rows": oov_labels,
        "repeated_target_label_rows": repeated_target_labels,
        "duplicate_ids_within_split": duplicate_ids,
        "unique_audit_keys": len({r["audit_key"] for r in records}),
        "duplicate_audit_key_rows": len(records) - len({r["audit_key"] for r in records}),
    }
    return records, audit


def _analyze_pair_overlap(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
) -> dict[str, Any]:
    """Analyze normalized text overlap and ID/label differences between two splits."""
    map_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    map_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows_a:
        map_a[r["audit_key"]].append(r)
    for r in rows_b:
        map_b[r["audit_key"]].append(r)

    shared_keys = set(map_a.keys()) & set(map_b.keys())
    ids_a = {r["example_id"] for r in rows_a}
    ids_b = {r["example_id"] for r in rows_b}
    shared_ids = ids_a & ids_b

    identical_label_keys = 0
    different_label_keys = 0
    rows_in_a = 0
    rows_in_b = 0

    for k in shared_keys:
        rows_in_a += len(map_a[k])
        rows_in_b += len(map_b[k])
        lbls_a = {tuple(r["labels"]) for r in map_a[k]}
        lbls_b = {tuple(r["labels"]) for r in map_b[k]}
        if lbls_a == lbls_b:
            identical_label_keys += 1
        else:
            different_label_keys += 1

    return {
        "shared_normalized_keys": len(shared_keys),
        "rows_in_first_split": rows_in_a,
        "rows_in_second_split": rows_in_b,
        "shared_example_ids": len(shared_ids),
        "keys_with_identical_labels": identical_label_keys,
        "keys_with_different_labels": different_label_keys,
    }


def run_prepare(
    output_dir: Path,
    seed: int = 42,
    smoke: bool = False,
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
    max_test_rows: int | None = None,
    dataset_dir: Path = DATASET_DIR,
) -> dict[str, Any]:
    """Execute the `prepare` pipeline stage and write audit and split artifacts."""
    ds, manifest, split_infos = load_local_dataset(dataset_dir)
    contract = verify_dataset_contract(ds, manifest, split_infos)
    label_names: list[str] = contract["label_names"]

    raw_records: dict[str, list[dict[str, Any]]] = {}
    raw_audits: dict[str, Any] = {}
    raw_stats: dict[str, Any] = {}

    for split_name in ["train", "validation", "test"]:
        recs, audit = _audit_raw_split(ds[split_name], label_names, split_name)
        raw_records[split_name] = recs
        raw_audits[split_name] = audit
        raw_stats[split_name] = _compute_split_stats(recs, label_names)

    pair_overlaps = {
        "train_validation": _analyze_pair_overlap(raw_records["train"], raw_records["validation"]),
        "train_test": _analyze_pair_overlap(raw_records["train"], raw_records["test"]),
        "validation_test": _analyze_pair_overlap(raw_records["validation"], raw_records["test"]),
    }

    # Analyze within-train duplicates before cross-split removal
    train_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_records["train"]:
        train_by_key[r["audit_key"]].append(r)

    within_train_identical_groups = 0
    within_train_identical_extra_rows = 0
    within_train_conflicting_groups = 0
    within_train_conflicting_rows = 0
    conflict_label_support: Counter[str] = Counter()

    for _, grp in train_by_key.items():
        if len(grp) > 1:
            unique_lbl_sets = {tuple(r["labels"]) for r in grp}
            if len(unique_lbl_sets) == 1:
                within_train_identical_groups += 1
                within_train_identical_extra_rows += len(grp) - 1
            else:
                within_train_conflicting_groups += 1
                within_train_conflicting_rows += len(grp)
                for r in grp:
                    for l in r["labels"]:
                        conflict_label_support[label_names[l]] += 1

    # Priority: test > validation > train
    test_keys = {r["audit_key"] for r in raw_records["test"] if r["invalid_reason"] is None}

    kept_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    exclusion_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
        "test": Counter(),
    }
    assignments_map: dict[tuple[str, int], dict[str, Any]] = {}

    # 1. Official test (kept intact unless invalid)
    for r in raw_records["test"]:
        if r["invalid_reason"] is not None:
            reason = f"invalid_{r['invalid_reason']}"
            exclusion_counts["test"][reason] += 1
            assignments_map[("test", r["row_index"])] = {
                "source_split": "test",
                "row_index": r["row_index"],
                "example_id": r["example_id"],
                "role": "excluded",
                "reason": reason,
            }
        else:
            kept_by_split["test"].append(r)
            assignments_map[("test", r["row_index"])] = {
                "source_split": "test",
                "row_index": r["row_index"],
                "example_id": r["example_id"],
                "role": "test",
            }

    # 2. Validation (drop overlaps with test)
    val_keys_kept: set[str] = set()
    for r in raw_records["validation"]:
        if r["invalid_reason"] is not None:
            reason = f"invalid_{r['invalid_reason']}"
            exclusion_counts["validation"][reason] += 1
            assignments_map[("validation", r["row_index"])] = {
                "source_split": "validation",
                "row_index": r["row_index"],
                "example_id": r["example_id"],
                "role": "excluded",
                "reason": reason,
            }
        elif r["audit_key"] in test_keys:
            reason = "cross_split_overlap_test"
            exclusion_counts["validation"][reason] += 1
            assignments_map[("validation", r["row_index"])] = {
                "source_split": "validation",
                "row_index": r["row_index"],
                "example_id": r["example_id"],
                "role": "excluded",
                "reason": reason,
            }
        else:
            kept_by_split["validation"].append(r)
            val_keys_kept.add(r["audit_key"])
            assignments_map[("validation", r["row_index"])] = {
                "source_split": "validation",
                "row_index": r["row_index"],
                "example_id": r["example_id"],
                "role": "validation",
            }

    # 3. Train (drop overlaps with test & validation; compact identical (audit_key, labels) pairs)
    train_after_leakage: list[dict[str, Any]] = []
    seen_train_key_labels: set[tuple[str, tuple[int, ...]]] = set()

    for r in raw_records["train"]:
        if r["invalid_reason"] is not None:
            reason = f"invalid_{r['invalid_reason']}"
            exclusion_counts["train"][reason] += 1
            assignments_map[("train", r["row_index"])] = {
                "source_split": "train",
                "row_index": r["row_index"],
                "example_id": r["example_id"],
                "role": "excluded",
                "reason": reason,
            }
        elif r["audit_key"] in test_keys:
            reason = "cross_split_overlap_test"
            exclusion_counts["train"][reason] += 1
            assignments_map[("train", r["row_index"])] = {
                "source_split": "train",
                "row_index": r["row_index"],
                "example_id": r["example_id"],
                "role": "excluded",
                "reason": reason,
            }
        elif r["audit_key"] in val_keys_kept:
            reason = "cross_split_overlap_validation"
            exclusion_counts["train"][reason] += 1
            assignments_map[("train", r["row_index"])] = {
                "source_split": "train",
                "row_index": r["row_index"],
                "example_id": r["example_id"],
                "role": "excluded",
                "reason": reason,
            }
        else:
            train_after_leakage.append(r)
            pair = (r["audit_key"], tuple(r["labels"]))
            if pair in seen_train_key_labels:
                reason = "train_duplicate_identical_labels"
                exclusion_counts["train"][reason] += 1
                assignments_map[("train", r["row_index"])] = {
                    "source_split": "train",
                    "row_index": r["row_index"],
                    "example_id": r["example_id"],
                    "role": "excluded",
                    "reason": reason,
                }
            else:
                seen_train_key_labels.add(pair)
                kept_by_split["train"].append(r)
                assignments_map[("train", r["row_index"])] = {
                    "source_split": "train",
                    "row_index": r["row_index"],
                    "example_id": r["example_id"],
                    "role": "train",
                }

    train_stats_after_leakage = _compute_split_stats(train_after_leakage, label_names)
    train_stats_after_compaction = _compute_split_stats(kept_by_split["train"], label_names)

    # Support impact from deduplication & conflicting-label retention
    label_support_impact = {}
    for lbl in label_names:
        raw_cnt = raw_stats["train"]["label_frequencies"][lbl]
        after_leak_cnt = train_stats_after_leakage["label_frequencies"][lbl]
        after_compact_cnt = train_stats_after_compaction["label_frequencies"][lbl]
        label_support_impact[lbl] = {
            "raw_train": raw_cnt,
            "after_cross_split_removal": after_leak_cnt,
            "after_identical_compaction": after_compact_cnt,
            "net_delta": after_compact_cnt - raw_cnt,
            "in_conflicting_text_groups_raw": conflict_label_support.get(lbl, 0),
        }

    # Apply deterministic subsetting if smoke or explicit max_*-rows requested
    if smoke:
        if max_train_rows is None:
            max_train_rows = SMOKE_DEFAULTS["train"]
        if max_val_rows is None:
            max_val_rows = SMOKE_DEFAULTS["validation"]
        if max_test_rows is None:
            max_test_rows = SMOKE_DEFAULTS["test"]

    subset_spec = {
        "smoke": bool(smoke),
        "max_train_rows": max_train_rows,
        "max_val_rows": max_val_rows,
        "max_test_rows": max_test_rows,
    }

    rng = random.Random(seed)
    limits = {"train": max_train_rows, "validation": max_val_rows, "test": max_test_rows}
    for split_name in ["train", "validation", "test"]:
        limit = limits[split_name]
        eligible = kept_by_split[split_name]
        if limit is not None and limit < len(eligible):
            chosen_indices = set(rng.sample(range(len(eligible)), limit))
            new_kept = []
            for pos, rec in enumerate(eligible):
                if pos in chosen_indices:
                    new_kept.append(rec)
                else:
                    exclusion_counts[split_name]["smoke_subset_omitted"] += 1
                    assignments_map[(split_name, rec["row_index"])] = {
                        "source_split": split_name,
                        "row_index": rec["row_index"],
                        "example_id": rec["example_id"],
                        "role": "excluded",
                        "reason": "smoke_subset_omitted",
                    }
            kept_by_split[split_name] = new_kept

    # Final ordered assignments
    ordered_assignments: list[dict[str, Any]] = []
    for split_name in ["train", "validation", "test"]:
        for r in raw_records[split_name]:
            ordered_assignments.append(assignments_map[(split_name, r["row_index"])])

    split_identity = compute_split_identity(ordered_assignments, seed=seed, subset_spec=subset_spec)

    final_stats = {
        split_name: _compute_split_stats(kept_by_split[split_name], label_names)
        for split_name in ["train", "validation", "test"]
    }
    zero_positive_train_labels = [
        lbl for lbl, cnt in final_stats["train"]["label_frequencies"].items() if cnt == 0
    ]

    # Define rare / low-support labels deterministically from train frequency before tuning/evaluation
    rare_label_threshold = 500
    rare_labels_train = [
        lbl for lbl in label_names if 0 < final_stats["train"]["label_frequencies"][lbl] < rare_label_threshold
    ]
    if not rare_labels_train:
        # Fallback for small smoke subsets: bottom 5 positive labels by train frequency
        sorted_pos = sorted(
            [(lbl, cnt) for lbl, cnt in final_stats["train"]["label_frequencies"].items() if cnt > 0],
            key=lambda x: x[1],
        )
        rare_labels_train = [lbl for lbl, _ in sorted_pos[:5]]

    audit_payload = {
        "environment": get_environment_info(),
        "dataset_contract": contract,
        "seed": seed,
        "split_identity": split_identity,
        "subset_spec": subset_spec,
        "normalization_rule": {
            "unicode": "NFKC",
            "case": "casefold",
            "whitespace": "collapse_to_single_space_and_strip",
        },
        "filtering_rules": {
            "cross_split_priority": ["test", "validation", "train"],
            "test_policy": "Preserve official test split intact (only invalid empty/OOV rows would be removed if any).",
            "within_train_identical_labels": "Compact exact (normalized_text, sorted_label_set) duplicates, keeping first occurrence.",
            "within_train_conflicting_labels": (
                "Retain distinct (normalized_text, sorted_label_set) variants as separate observations so genuine "
                "annotator ambiguity is preserved without inflating identical repeats."
            ),
        },
        "raw_audit": raw_audits,
        "raw_stats": raw_stats,
        "cross_split_overlaps": pair_overlaps,
        "within_train_duplication": {
            "identical_label_groups": within_train_identical_groups,
            "identical_label_extra_rows": within_train_identical_extra_rows,
            "conflicting_label_groups": within_train_conflicting_groups,
            "conflicting_label_total_rows": within_train_conflicting_rows,
            "label_support_impact": label_support_impact,
        },
        "exclusions_by_split": {s: dict(c) for s, c in exclusion_counts.items()},
        "final_sizes": {s: len(kept_by_split[s]) for s in ["train", "validation", "test"]},
        "final_stats": final_stats,
        "zero_positive_train_labels": zero_positive_train_labels,
        "rare_label_definition": {
            "criterion": f"train_frequency < {rare_label_threshold}" if not smoke else "bottom_5_positive_train_labels_for_smoke",
            "threshold": rare_label_threshold,
            "labels": rare_labels_train,
        },
    }

    split_meta = {
        "seed": seed,
        "split_identity": split_identity,
        "subset_spec": subset_spec,
        "dataset_revision": contract["revision"],
        "label_names": label_names,
        "final_sizes": audit_payload["final_sizes"],
        "rare_labels": rare_labels_train,
        "zero_positive_train_labels": zero_positive_train_labels,
        "assignments_file": "splits/assignments.jsonl",
    }

    ensure_dir(output_dir)
    write_json(output_dir / "data_audit.json", audit_payload)
    write_jsonl(output_dir / "splits" / "assignments.jsonl", ordered_assignments)
    write_json(output_dir / "splits" / "split_meta.json", split_meta)

    return audit_payload


def load_prepared_data(
    output_dir: Path,
    dataset_dir: Path = DATASET_DIR,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load split datasets strictly according to saved `splits/assignments.jsonl` and `split_meta.json`."""
    meta_path = output_dir / "splits" / "split_meta.json"
    assignments_path = output_dir / "splits" / "assignments.jsonl"
    if not meta_path.exists() or not assignments_path.exists():
        raise FileNotFoundError(
            f"Artefak pembagian data tidak ditemukan di {output_dir / 'splits'}. Jalankan `prepare` terlebih dahulu."
        )

    split_meta = read_json(meta_path)
    assignments = read_jsonl(assignments_path)

    # Verify split identity integrity
    expected_identity = split_meta["split_identity"]
    actual_identity = compute_split_identity(
        assignments,
        seed=split_meta["seed"],
        subset_spec=split_meta["subset_spec"],
    )
    if actual_identity != expected_identity:
        raise ValueError(
            f"Identitas daftar pembagian tidak cocok: expected={expected_identity}, actual={actual_identity}"
        )

    ds, _, _ = load_local_dataset(dataset_dir)
    label_names: list[str] = split_meta["label_names"]

    role_data: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for row in assignments:
        role = row["role"]
        if role not in role_data:
            continue
        src_split = row["source_split"]
        idx = row["row_index"]
        item = ds[src_split][idx]
        role_data[role].append(
            {
                "example_id": row["example_id"],
                "source_split": src_split,
                "row_index": idx,
                "text": item["text"],
                "labels": sorted(set(item["labels"])),
            }
        )

    return role_data, split_meta
