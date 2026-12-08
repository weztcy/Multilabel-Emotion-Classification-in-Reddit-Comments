"""Stage `evaluate`: final test evaluation, subgroup breakdown, and error analysis."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.modeling import compute_multilabel_metrics, encode_multihot
from src.prepare import load_prepared_data
from src.utils import ensure_dir, read_json, write_json, write_jsonl


def _per_label_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compute per-label precision, recall, F1, and support for all 28 labels."""
    prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    support = y_true.sum(axis=0)
    pred_count = y_pred.sum(axis=0)

    rows: list[dict[str, Any]] = []
    zero_support_labels: list[str] = []
    for j, lbl in enumerate(label_names):
        sup = int(support[j])
        if sup == 0:
            zero_support_labels.append(lbl)
        rows.append(
            {
                "label": lbl,
                "support": sup,
                "predicted_count": int(pred_count[j]),
                "precision": round(float(prec[j]), 6),
                "recall": round(float(rec[j]), 6),
                "f1": round(float(f1[j]), 6),
            }
        )
    return rows, zero_support_labels


def _subgroup_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute multilabel metrics on a boolean subset of rows."""
    n = int(mask.sum())
    if n == 0:
        return {"num_examples": 0}
    yt = y_true[mask]
    yp = y_pred[mask]
    m = compute_multilabel_metrics(yt, yp)
    return {
        "num_examples": n,
        "micro_f1": round(m["micro_f1"], 6),
        "macro_f1": round(m["macro_f1"], 6),
        "micro_precision": round(m["micro_precision"], 6),
        "micro_recall": round(m["micro_recall"], 6),
        "subset_accuracy": round(m["subset_accuracy"], 6),
        "avg_predicted_labels": round(m["avg_predicted_labels"], 4),
    }


def _rare_label_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str],
    rare_labels: list[str],
    per_label_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize performance on the pre-registered rare label group."""
    indices = [label_names.index(lbl) for lbl in rare_labels if lbl in label_names]
    if not indices:
        return {"labels": [], "num_labels": 0}

    yt_sub = y_true[:, indices]
    yp_sub = y_pred[:, indices]
    by_label = {r["label"]: r for r in per_label_rows}
    rows = [by_label[lbl] for lbl in rare_labels if lbl in by_label]
    total_support = int(yt_sub.sum())

    return {
        "labels": rare_labels,
        "num_labels": len(indices),
        "total_test_support": total_support,
        "group_micro_f1": round(float(f1_score(yt_sub, yp_sub, average="micro", zero_division=0)), 6),
        "group_macro_f1": round(float(np.mean([r["f1"] for r in rows])), 6) if rows else 0.0,
        "per_label": rows,
    }


def _error_analysis(
    test_rows: list[dict[str, Any]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    label_names: list[str],
    rare_labels: list[str],
) -> dict[str, Any]:
    """Perform systematic FP/FN, confusion-pair, neutral-ambiguity, and example inspection."""
    extra_fp: Counter[str] = Counter()
    missed_fn: Counter[str] = Counter()
    confused_pairs: Counter[tuple[str, str]] = Counter()
    neutral_idx = label_names.index("neutral")
    rare_set = set(rare_labels)

    neutral_fp_true_labels: Counter[str] = Counter()
    neutral_fn_pred_labels: Counter[str] = Counter()
    neutral_fp_count = 0
    neutral_fn_count = 0

    for i in range(len(test_rows)):
        true_set = set(np.where(y_true[i] == 1)[0].tolist())
        pred_set = set(np.where(y_pred[i] == 1)[0].tolist())
        missed = true_set - pred_set
        extra = pred_set - true_set

        for m in missed:
            missed_fn[label_names[m]] += 1
        for e in extra:
            extra_fp[label_names[e]] += 1
        for m in missed:
            for e in extra:
                confused_pairs[(label_names[m], label_names[e])] += 1

        if neutral_idx in extra:
            neutral_fp_count += 1
            for t in true_set:
                neutral_fp_true_labels[label_names[t]] += 1
        if neutral_idx in missed:
            neutral_fn_count += 1
            for p in pred_set:
                neutral_fn_pred_labels[label_names[p]] += 1

    def _format_example(idx: int, category: str) -> dict[str, Any]:
        true_lbls = [label_names[j] for j in np.where(y_true[idx] == 1)[0]]
        pred_lbls = [label_names[j] for j in np.where(y_pred[idx] == 1)[0]]
        top_idx = np.argsort(-scores[idx])[:5]
        return {
            "category": category,
            "example_id": test_rows[idx]["example_id"],
            "text": test_rows[idx]["text"],
            "target_labels": true_lbls,
            "predicted_labels": pred_lbls,
            "top_5_scores": [
                {"label": label_names[int(j)], "score": round(float(scores[idx, j]), 4)}
                for j in top_idx
            ],
        }

    # Deterministic selection rules for qualitative inspection examples
    examples: list[dict[str, Any]] = []
    used_indices: set[int] = set()

    # 1. Exact multi-label match (len >= 2)
    for i in range(len(test_rows)):
        if y_true[i].sum() >= 2 and np.array_equal(y_true[i], y_pred[i]):
            examples.append(_format_example(i, "success_multilabel_exact"))
            used_indices.add(i)
            break

    # 2. Successful rare-label prediction
    for i in range(len(test_rows)):
        if i in used_indices:
            continue
        true_names = {label_names[j] for j in np.where(y_true[i] == 1)[0]}
        pred_names = {label_names[j] for j in np.where(y_pred[i] == 1)[0]}
        if (true_names & rare_set) and (true_names & pred_names & rare_set):
            examples.append(_format_example(i, "success_rare_label"))
            used_indices.add(i)
            break

    # 3. Missed multi-label (partial or full miss on multi-label comment)
    for i in range(len(test_rows)):
        if i in used_indices:
            continue
        if y_true[i].sum() >= 2 and not np.array_equal(y_true[i], y_pred[i]) and y_pred[i].sum() >= 1:
            examples.append(_format_example(i, "failure_multilabel_miss"))
            used_indices.add(i)
            break

    # 4. Neutral false positive on emotional comment
    for i in range(len(test_rows)):
        if i in used_indices:
            continue
        if y_true[i, neutral_idx] == 0 and y_pred[i, neutral_idx] == 1:
            examples.append(_format_example(i, "failure_neutral_overprediction"))
            used_indices.add(i)
            break

    # 5. Neutral + emotion ambiguous ground truth
    for i in range(len(test_rows)):
        if i in used_indices:
            continue
        if y_true[i, neutral_idx] == 1 and y_true[i].sum() >= 2 and not np.array_equal(y_true[i], y_pred[i]):
            examples.append(_format_example(i, "ambiguity_neutral_with_emotion"))
            used_indices.add(i)
            break

    # 6. Confused non-neutral emotion pair
    for i in range(len(test_rows)):
        if i in used_indices:
            continue
        if y_true[i, neutral_idx] == 0 and y_pred[i, neutral_idx] == 0 and not np.array_equal(y_true[i], y_pred[i]):
            examples.append(_format_example(i, "failure_emotion_confusion"))
            used_indices.add(i)
            break

    return {
        "top_extra_predicted_labels": [
            {"label": lbl, "false_positives": cnt} for lbl, cnt in extra_fp.most_common(10)
        ],
        "top_missed_labels": [
            {"label": lbl, "false_negatives": cnt} for lbl, cnt in missed_fn.most_common(10)
        ],
        "top_confused_pairs": [
            {"true_missed": pair[0], "predicted_extra": pair[1], "count": cnt}
            for pair, cnt in confused_pairs.most_common(15)
        ],
        "neutral_ambiguity_stats": {
            "neutral_false_positives": neutral_fp_count,
            "top_true_labels_when_neutral_overpredicted": [
                {"label": lbl, "count": cnt} for lbl, cnt in neutral_fp_true_labels.most_common(10)
            ],
            "neutral_false_negatives": neutral_fn_count,
            "top_predicted_labels_when_neutral_missed": [
                {"label": lbl, "count": cnt} for lbl, cnt in neutral_fn_pred_labels.most_common(10)
            ],
        },
        "selection_rules": [
            "First exact multi-label match (target >= 2)",
            "First test row with correctly predicted rare label",
            "First multi-label test row with missed label(s)",
            "First non-neutral comment falsely predicted as neutral",
            "First ground-truth neutral+emotion ambiguous comment with prediction mismatch",
            "First non-neutral emotion confusion example",
        ],
        "inspection_examples": examples,
    }


def run_evaluate(output_dir: Path) -> dict[str, Any]:
    """Evaluate baseline and selected model on identical locked test split IDs."""
    eff_path = output_dir / "effective_config.json"
    if not eff_path.exists():
        raise FileNotFoundError(
            f"Konfigurasi efektif tidak ditemukan: {eff_path}. Jalankan `train` terlebih dahulu."
        )
    effective_config = read_json(eff_path)
    role_data, split_meta = load_prepared_data(output_dir)
    if split_meta["split_identity"] != effective_config["split_identity"]:
        raise ValueError("Split identity pada evaluate tidak cocok dengan effective_config.json!")

    label_names: list[str] = split_meta["label_names"]
    num_labels = len(label_names)
    rare_labels: list[str] = split_meta["rare_labels"]

    test_rows = role_data["test"]
    texts = [r["text"] for r in test_rows]
    y_true = encode_multihot([r["labels"] for r in test_rows], num_labels)

    baseline = joblib.load(output_dir / effective_config["baseline_model_path"])
    selected = joblib.load(output_dir / effective_config["selected_model_path"])

    models_to_eval = [
        ("baseline_always_neutral", baseline),
        (selected.model_name, selected),
    ]

    evaluation_rows: list[dict[str, Any]] = []
    model_results: dict[str, Any] = {}

    single_mask = y_true.sum(axis=1) == 1
    multi_mask = y_true.sum(axis=1) > 1

    for model_key, model_obj in models_to_eval:
        preds, scores, fallbacks = model_obj.predict_with_details(texts)
        overall = compute_multilabel_metrics(y_true, preds)
        overall_rounded = {
            "micro_f1": round(overall["micro_f1"], 6),
            "macro_f1": round(overall["macro_f1"], 6),
            "micro_precision": round(overall["micro_precision"], 6),
            "micro_recall": round(overall["micro_recall"], 6),
            "macro_precision": round(float(precision_score(y_true, preds, average="macro", zero_division=0)), 6),
            "macro_recall": round(float(recall_score(y_true, preds, average="macro", zero_division=0)), 6),
            "subset_accuracy": round(overall["subset_accuracy"], 6),
            "avg_predicted_labels": round(overall["avg_predicted_labels"], 4),
            "empty_predictions": overall["empty_predictions"],
            "fallback_count": int(sum(fallbacks)),
        }

        per_label, zero_sup = _per_label_metrics(y_true, preds, label_names)
        pred_count_dist = Counter(int(c) for c in preds.sum(axis=1).tolist())
        true_count_dist = Counter(int(c) for c in y_true.sum(axis=1).tolist())

        model_results[model_key] = {
            "overall": overall_rounded,
            "single_label_subset": _subgroup_metrics(y_true, preds, single_mask),
            "multi_label_subset": _subgroup_metrics(y_true, preds, multi_mask),
            "rare_labels_summary": _rare_label_summary(y_true, preds, label_names, rare_labels, per_label),
            "predicted_label_count_distribution": {str(k): pred_count_dist[k] for k in sorted(pred_count_dist)},
            "true_label_count_distribution": {str(k): true_count_dist[k] for k in sorted(true_count_dist)},
            "zero_support_test_labels": zero_sup,
            "per_label": per_label,
        }

        if model_key != "baseline_always_neutral":
            model_results[model_key]["error_analysis"] = _error_analysis(
                test_rows=test_rows,
                y_true=y_true,
                y_pred=preds,
                scores=scores,
                label_names=label_names,
                rare_labels=rare_labels,
            )

        for i, row in enumerate(test_rows):
            true_names = [label_names[j] for j in np.where(y_true[i] == 1)[0]]
            pred_names = [label_names[j] for j in np.where(preds[i] == 1)[0]]
            evaluation_rows.append(
                {
                    "example_id": row["example_id"],
                    "source_split": row["source_split"],
                    "row_index": row["row_index"],
                    "model": model_key,
                    "split": "test",
                    "target_labels": true_names,
                    "predicted_labels": pred_names,
                    "fallback_applied": bool(fallbacks[i]),
                    "scores": [round(float(s), 6) for s in scores[i]],
                }
            )

    base_ov = model_results["baseline_always_neutral"]["overall"]
    sel_ov = model_results[selected.model_name]["overall"]

    final_metrics = {
        "split": "test",
        "split_identity": split_meta["split_identity"],
        "seed": split_meta["seed"],
        "num_test_examples": len(test_rows),
        "label_names": label_names,
        "rare_label_definition": effective_config.get("rare_label_definition", {}),
        "metric_notes": {
            "primary_metric": "micro_f1",
            "secondary_metrics": ["macro_f1", "subset_accuracy"],
            "rounding": "6 decimal places for F1/precision/recall/accuracy; 4 decimal places for averages",
            "units": "proportion [0, 1] for classification metrics; count per comment for label counts",
            "zero_division": 0,
        },
        "baseline_model_name": "baseline_always_neutral",
        "selected_model_name": selected.model_name,
        "comparison": {
            "micro_f1_delta": round(sel_ov["micro_f1"] - base_ov["micro_f1"], 6),
            "macro_f1_delta": round(sel_ov["macro_f1"] - base_ov["macro_f1"], 6),
            "subset_accuracy_delta": round(sel_ov["subset_accuracy"] - base_ov["subset_accuracy"], 6),
        },
        "models": model_results,
    }

    ensure_dir(output_dir / "metrics")
    ensure_dir(output_dir / "predictions")
    write_json(output_dir / "metrics" / "final.json", final_metrics)
    write_jsonl(output_dir / "predictions" / "evaluation.jsonl", evaluation_rows)

    return final_metrics
