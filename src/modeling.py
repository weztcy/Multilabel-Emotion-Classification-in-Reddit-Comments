"""Stage `train`: baseline, TF-IDF + OvR Logistic Regression candidates, and validation tuning."""

from __future__ import annotations

import csv
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.features import build_vectorizer, encode_multihot, verify_informal_tokenization
from src.prepare import load_prepared_data
from src.utils import ensure_dir, get_environment_info, read_json, write_json

MIN_VAL_POS_SUPPORT = 30
MIN_VAL_NEG_SUPPORT = 30


class ConstantBinaryEstimator:
    """Fallback binary estimator when a label has only one class in train."""

    def __init__(self, constant_class: int) -> None:
        self.constant_class = int(constant_class)

    def predict_proba(self, X: Any) -> np.ndarray:
        n = X.shape[0]
        probs = np.zeros((n, 2), dtype=np.float64)
        if self.constant_class == 1:
            probs[:, 1] = 1.0
        else:
            probs[:, 0] = 1.0
        return probs


class AlwaysNeutralBaseline:
    """Baseline classifier that always predicts `neutral`."""

    def __init__(self, label_names: list[str]) -> None:
        self.label_names = list(label_names)
        self.neutral_idx = self.label_names.index("neutral")
        self.model_name = "baseline_always_neutral"

    def predict_scores(self, texts: list[str]) -> np.ndarray:
        scores = np.zeros((len(texts), len(self.label_names)), dtype=np.float64)
        scores[:, self.neutral_idx] = 1.0
        return scores

    def predict_with_details(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, list[bool]]:
        scores = self.predict_scores(texts)
        preds = np.zeros_like(scores, dtype=np.int32)
        preds[:, self.neutral_idx] = 1
        fallbacks = [False] * len(texts)
        return preds, scores, fallbacks


def decode_predictions(
    scores: np.ndarray,
    label_names: list[str],
    thresholds: list[float] | np.ndarray,
    neutral_rule: str = "allow_cooccurrence",
    fallback_rule: str = "argmax",
) -> tuple[np.ndarray, list[bool]]:
    """Decode score matrix (N, L) into binary multi-hot predictions with fixed rules."""
    thr = np.asarray(thresholds, dtype=np.float64)
    preds = (scores >= thr[None, :]).astype(np.int32)
    neutral_idx = label_names.index("neutral")

    if neutral_rule == "exclusive_if_other_emotion":
        non_neutral_mask = np.ones(len(label_names), dtype=bool)
        non_neutral_mask[neutral_idx] = False
        has_other = preds[:, non_neutral_mask].sum(axis=1) > 0
        preds[has_other, neutral_idx] = 0
    elif neutral_rule != "allow_cooccurrence":
        raise ValueError(f"neutral_rule tidak dikenal: {neutral_rule}")

    fallbacks: list[bool] = [False] * scores.shape[0]
    if fallback_rule == "argmax":
        empty_rows = np.where(preds.sum(axis=1) == 0)[0]
        for row_idx in empty_rows:
            best_idx = int(np.argmax(scores[row_idx]))
            preds[row_idx, best_idx] = 1
            fallbacks[int(row_idx)] = True
    elif fallback_rule != "none":
        raise ValueError(f"fallback_rule tidak dikenal: {fallback_rule}")

    return preds, fallbacks


class MultilabelOvRModel:
    """TF-IDF + One-vs-Rest Logistic Regression multilabel emotion classifier."""

    def __init__(
        self,
        model_name: str,
        vectorizer: Any,
        estimators: list[Any],
        label_names: list[str],
        thresholds: list[float],
        threshold_strategy: str,
        neutral_rule: str,
        fallback_rule: str,
        zero_positive_labels: list[str],
        params: dict[str, Any],
    ) -> None:
        self.model_name = model_name
        self.vectorizer = vectorizer
        self.estimators = estimators
        self.label_names = list(label_names)
        self.thresholds = [float(t) for t in thresholds]
        self.threshold_strategy = threshold_strategy
        self.neutral_rule = neutral_rule
        self.fallback_rule = fallback_rule
        self.zero_positive_labels = list(zero_positive_labels)
        self.params = dict(params)

    def predict_scores(self, texts: list[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        n_samples = X.shape[0]
        n_labels = len(self.label_names)
        scores = np.zeros((n_samples, n_labels), dtype=np.float64)
        for j, est in enumerate(self.estimators):
            probs = est.predict_proba(X)
            scores[:, j] = probs[:, 1]
        return scores

    def predict_with_details(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, list[bool]]:
        scores = self.predict_scores(texts)
        preds, fallbacks = decode_predictions(
            scores=scores,
            label_names=self.label_names,
            thresholds=self.thresholds,
            neutral_rule=self.neutral_rule,
            fallback_rule=self.fallback_rule,
        )
        return preds, scores, fallbacks


def compute_multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute core multilabel classification metrics."""
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "avg_predicted_labels": float(y_pred.sum(axis=1).mean()) if len(y_pred) > 0 else 0.0,
        "empty_predictions": int((y_pred.sum(axis=1) == 0).sum()),
    }


def _sweep_global_threshold(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    label_names: list[str],
    neutral_rule: str = "allow_cooccurrence",
) -> tuple[float, dict[str, Any]]:
    """Find best global threshold on validation using micro-F1 (macro-F1 tie-breaker)."""
    best_thr = 0.50
    best_key = (-1.0, -1.0)
    best_metrics: dict[str, Any] = {}

    for thr in np.round(np.arange(0.10, 0.86, 0.01), 2):
        preds, _ = decode_predictions(
            val_scores,
            label_names,
            [float(thr)] * len(label_names),
            neutral_rule=neutral_rule,
            fallback_rule="argmax",
        )
        metrics = compute_multilabel_metrics(y_val, preds)
        key = (round(metrics["micro_f1"], 8), round(metrics["macro_f1"], 8))
        if key > best_key:
            best_key = key
            best_thr = float(thr)
            best_metrics = metrics
    return best_thr, best_metrics


def _tune_per_label_thresholds(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    label_names: list[str],
    global_thr: float,
    min_pos: int = MIN_VAL_POS_SUPPORT,
    min_neg: int = MIN_VAL_NEG_SUPPORT,
) -> tuple[list[float], dict[str, Any]]:
    """Tune per-label thresholds only for labels with sufficient positive & negative support."""
    n_labels = len(label_names)
    thresholds = [global_thr] * n_labels
    tuned_labels: list[str] = []
    skipped_labels: list[dict[str, Any]] = []
    grid = np.round(np.arange(0.15, 0.81, 0.02), 2)

    for j, lbl in enumerate(label_names):
        pos = int(y_val[:, j].sum())
        neg = int(len(y_val) - pos)
        if pos < min_pos or neg < min_neg:
            skipped_labels.append({"label": lbl, "pos": pos, "neg": neg})
            continue
        tuned_labels.append(lbl)
        y_col = y_val[:, j]
        s_col = val_scores[:, j]
        best_t = global_thr
        best_f1 = f1_score(y_col, (s_col >= global_thr).astype(int), zero_division=0)
        for t in grid:
            f1 = f1_score(y_col, (s_col >= t).astype(int), zero_division=0)
            if f1 > best_f1 + 1e-8:
                best_f1 = f1
                best_t = float(t)
        thresholds[j] = float(best_t)

    details = {
        "min_pos_support": min_pos,
        "min_neg_support": min_neg,
        "tuned_label_count": len(tuned_labels),
        "tuned_labels": tuned_labels,
        "skipped_low_support_labels": skipped_labels,
    }
    return thresholds, details


def _train_ovr_candidate(
    X_train: Any,
    y_train: np.ndarray,
    label_names: list[str],
    class_weight: str | None,
    C: float,
    seed: int,
    max_iter: int = 1000,
) -> tuple[list[Any], list[str], list[str]]:
    """Fit 28 independent binary Logistic Regression models with warning capture."""
    estimators: list[Any] = []
    zero_positive_labels: list[str] = []
    warnings_list: list[str] = []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for j, lbl in enumerate(label_names):
            y_col = y_train[:, j]
            n_pos = int(y_col.sum())
            if n_pos == 0:
                zero_positive_labels.append(lbl)
                estimators.append(ConstantBinaryEstimator(0))
                continue
            if n_pos == len(y_col):
                estimators.append(ConstantBinaryEstimator(1))
                continue
            clf = LogisticRegression(
                C=C,
                class_weight=class_weight,
                solver="lbfgs",
                max_iter=max_iter,
                random_state=seed,
            )
            clf.fit(X_train, y_col)
            estimators.append(clf)

        for w in caught:
            msg = f"{w.category.__name__}: {w.message}"
            if msg not in warnings_list:
                warnings_list.append(msg)

    return estimators, zero_positive_labels, warnings_list


def run_train(
    output_dir: Path,
    seed: int = 42,
    max_iter: int = 1000,
) -> dict[str, Any]:
    """Train baseline and candidate OvR Logistic Regression models, tune on validation, and save."""
    role_data, split_meta = load_prepared_data(output_dir)
    label_names: list[str] = split_meta["label_names"]
    num_labels = len(label_names)

    train_rows = role_data["train"]
    val_rows = role_data["validation"]

    X_train_texts = [r["text"] for r in train_rows]
    y_train = encode_multihot([r["labels"] for r in train_rows], num_labels)

    X_val_texts = [r["text"] for r in val_rows]
    y_val = encode_multihot([r["labels"] for r in val_rows], num_labels)

    tokenization_checks = verify_informal_tokenization()

    experiments: list[dict[str, Any]] = []
    models_dir = ensure_dir(output_dir / "models")
    training_dir = ensure_dir(output_dir / "training")

    # 1. Baseline: always predict `neutral`
    t0 = time.perf_counter()
    baseline = AlwaysNeutralBaseline(label_names)
    base_val_preds, _, _ = baseline.predict_with_details(X_val_texts)
    base_val_metrics = compute_multilabel_metrics(y_val, base_val_preds)
    base_duration = time.perf_counter() - t0

    experiments.append(
        {
            "experiment_id": "baseline_always_neutral",
            "model_family": "always_neutral",
            "feature_set": "none",
            "class_weight": "none",
            "C": "",
            "threshold_strategy": "fixed_neutral",
            "global_threshold": "",
            "neutral_rule": "always_neutral",
            "train_examples": len(train_rows),
            "val_examples": len(val_rows),
            "seed": seed,
            "duration_sec": round(base_duration, 3),
            "val_micro_f1": round(base_val_metrics["micro_f1"], 6),
            "val_macro_f1": round(base_val_metrics["macro_f1"], 6),
            "val_subset_accuracy": round(base_val_metrics["subset_accuracy"], 6),
            "val_avg_pred_labels": round(base_val_metrics["avg_predicted_labels"], 4),
            "status": "completed",
            "warnings": "",
        }
    )

    joblib.dump(baseline, models_dir / "baseline.joblib")
    write_json(
        models_dir / "baseline_config.json",
        {
            "model_name": baseline.model_name,
            "label_names": label_names,
            "rule": "always_predict_neutral",
            "neutral_index": baseline.neutral_idx,
            "val_metrics": base_val_metrics,
        },
    )

    # 2. Candidate specs (fit vectorizers cleanly on train only)
    candidate_specs = [
        {"id": "logreg_w12_default_C1", "feature_set": "word_1_2", "class_weight": None, "C": 1.0},
        {"id": "logreg_w12_default_C2", "feature_set": "word_1_2", "class_weight": None, "C": 2.0},
        {"id": "logreg_w12_default_C4", "feature_set": "word_1_2", "class_weight": None, "C": 4.0},
        {"id": "logreg_w12_balanced_C1", "feature_set": "word_1_2", "class_weight": "balanced", "C": 1.0},
        {"id": "logreg_w12_char35_default_C2", "feature_set": "word_1_2_char_3_5", "class_weight": None, "C": 2.0},
        {"id": "logreg_w12_char35_balanced_C1", "feature_set": "word_1_2_char_3_5", "class_weight": "balanced", "C": 1.0},
    ]

    fitted_vectorizers: dict[str, tuple[Any, Any, Any]] = {}
    candidate_records: list[dict[str, Any]] = []

    best_selection: dict[str, Any] | None = None
    best_key = (-1.0, -1.0)
    best_model_obj: MultilabelOvRModel | None = None

    for spec in candidate_specs:
        feat_set = spec["feature_set"]
        t_start = time.perf_counter()

        if feat_set not in fitted_vectorizers:
            vec = build_vectorizer(feature_set=feat_set)
            X_tr = vec.fit_transform(X_train_texts)
            X_va = vec.transform(X_val_texts)
            fitted_vectorizers[feat_set] = (vec, X_tr, X_va)
        vec, X_tr, X_va = fitted_vectorizers[feat_set]

        estimators, zero_pos, warns = _train_ovr_candidate(
            X_train=X_tr,
            y_train=y_train,
            label_names=label_names,
            class_weight=spec["class_weight"],
            C=spec["C"],
            seed=seed,
            max_iter=max_iter,
        )

        # Predict probabilities on validation
        val_scores = np.zeros((len(val_rows), num_labels), dtype=np.float64)
        for j, est in enumerate(estimators):
            val_scores[:, j] = est.predict_proba(X_va)[:, 1]

        # Strategy A: Default 0.50 threshold
        default_preds, _ = decode_predictions(
            val_scores, label_names, [0.50] * num_labels, neutral_rule="allow_cooccurrence", fallback_rule="argmax"
        )
        default_metrics = compute_multilabel_metrics(y_val, default_preds)

        # Strategy B: Global threshold sweep (allow_cooccurrence)
        best_global_thr, global_metrics = _sweep_global_threshold(
            y_val, val_scores, label_names, neutral_rule="allow_cooccurrence"
        )

        # Strategy C: Per-label support-gated thresholds (allow_cooccurrence)
        per_label_thrs, per_label_info = _tune_per_label_thresholds(
            y_val, val_scores, label_names, global_thr=best_global_thr
        )
        per_label_preds, _ = decode_predictions(
            val_scores, label_names, per_label_thrs, neutral_rule="allow_cooccurrence", fallback_rule="argmax"
        )
        per_label_metrics = compute_multilabel_metrics(y_val, per_label_preds)

        # Strategy D: Neutral compatibility check on the better threshold vector (global vs per-label)
        global_key = (round(global_metrics["micro_f1"], 8), round(global_metrics["macro_f1"], 8))
        per_label_key = (round(per_label_metrics["micro_f1"], 8), round(per_label_metrics["macro_f1"], 8))

        if per_label_key > global_key:
            chosen_strat = "per_label_support_gated"
            chosen_thrs = per_label_thrs
            allow_metrics = per_label_metrics
        else:
            chosen_strat = "global_sweep"
            chosen_thrs = [best_global_thr] * num_labels
            allow_metrics = global_metrics

        excl_preds, _ = decode_predictions(
            val_scores, label_names, chosen_thrs, neutral_rule="exclusive_if_other_emotion", fallback_rule="argmax"
        )
        excl_metrics = compute_multilabel_metrics(y_val, excl_preds)

        allow_key = (round(allow_metrics["micro_f1"], 8), round(allow_metrics["macro_f1"], 8))
        excl_key = (round(excl_metrics["micro_f1"], 8), round(excl_metrics["macro_f1"], 8))

        if excl_key > allow_key:
            chosen_neutral_rule = "exclusive_if_other_emotion"
            final_cand_metrics = excl_metrics
            final_cand_key = excl_key
        else:
            chosen_neutral_rule = "allow_cooccurrence"
            final_cand_metrics = allow_metrics
            final_cand_key = allow_key

        duration = time.perf_counter() - t_start
        warn_str = "; ".join(warns)
        if zero_pos:
            zp_note = f"zero_positive_train_labels={','.join(zero_pos)}"
            warn_str = f"{warn_str}; {zp_note}".strip("; ")

        # Log default 0.50, global sweep, and per-label/final rows in experiments.csv
        base_row = {
            "model_family": "ovr_logistic_regression",
            "feature_set": feat_set,
            "class_weight": spec["class_weight"] or "default",
            "C": spec["C"],
            "train_examples": len(train_rows),
            "val_examples": len(val_rows),
            "seed": seed,
            "duration_sec": round(duration, 3),
            "status": "completed_with_warnings" if warn_str else "completed",
            "warnings": warn_str,
        }

        experiments.append(
            {
                "experiment_id": f"{spec['id']}__thr_default_0.50",
                **base_row,
                "threshold_strategy": "default_0.50",
                "global_threshold": 0.50,
                "neutral_rule": "allow_cooccurrence",
                "val_micro_f1": round(default_metrics["micro_f1"], 6),
                "val_macro_f1": round(default_metrics["macro_f1"], 6),
                "val_subset_accuracy": round(default_metrics["subset_accuracy"], 6),
                "val_avg_pred_labels": round(default_metrics["avg_predicted_labels"], 4),
            }
        )
        experiments.append(
            {
                "experiment_id": f"{spec['id']}__thr_global",
                **base_row,
                "threshold_strategy": "global_sweep",
                "global_threshold": best_global_thr,
                "neutral_rule": "allow_cooccurrence",
                "val_micro_f1": round(global_metrics["micro_f1"], 6),
                "val_macro_f1": round(global_metrics["macro_f1"], 6),
                "val_subset_accuracy": round(global_metrics["subset_accuracy"], 6),
                "val_avg_pred_labels": round(global_metrics["avg_predicted_labels"], 4),
            }
        )
        experiments.append(
            {
                "experiment_id": f"{spec['id']}__thr_per_label_gated",
                **base_row,
                "threshold_strategy": "per_label_support_gated",
                "global_threshold": best_global_thr,
                "neutral_rule": "allow_cooccurrence",
                "val_micro_f1": round(per_label_metrics["micro_f1"], 6),
                "val_macro_f1": round(per_label_metrics["macro_f1"], 6),
                "val_subset_accuracy": round(per_label_metrics["subset_accuracy"], 6),
                "val_avg_pred_labels": round(per_label_metrics["avg_predicted_labels"], 4),
            }
        )
        if chosen_neutral_rule == "exclusive_if_other_emotion":
            experiments.append(
                {
                    "experiment_id": f"{spec['id']}__neutral_exclusive",
                    **base_row,
                    "threshold_strategy": chosen_strat,
                    "global_threshold": best_global_thr,
                    "neutral_rule": "exclusive_if_other_emotion",
                    "val_micro_f1": round(excl_metrics["micro_f1"], 6),
                    "val_macro_f1": round(excl_metrics["macro_f1"], 6),
                    "val_subset_accuracy": round(excl_metrics["subset_accuracy"], 6),
                    "val_avg_pred_labels": round(excl_metrics["avg_predicted_labels"], 4),
                }
            )

        cand_summary = {
            "candidate_id": spec["id"],
            "feature_set": feat_set,
            "class_weight": spec["class_weight"] or "default",
            "C": spec["C"],
            "vocab_size": int(X_tr.shape[1]),
            "duration_sec": round(duration, 3),
            "default_0.50_metrics": default_metrics,
            "global_sweep": {"threshold": best_global_thr, "metrics": global_metrics},
            "per_label_support_gated": {
                "metrics": per_label_metrics,
                "details": per_label_info,
                "thresholds": {label_names[i]: per_label_thrs[i] for i in range(num_labels)},
            },
            "neutral_rule_comparison": {
                "allow_cooccurrence": allow_metrics,
                "exclusive_if_other_emotion": excl_metrics,
                "selected_neutral_rule": chosen_neutral_rule,
            },
            "selected_strategy_for_candidate": chosen_strat,
            "final_validation_metrics": final_cand_metrics,
            "zero_positive_train_labels": zero_pos,
            "warnings": warns,
        }
        candidate_records.append(cand_summary)

        if final_cand_key > best_key:
            best_key = final_cand_key
            best_selection = cand_summary
            best_model_obj = MultilabelOvRModel(
                model_name=spec["id"],
                vectorizer=vec,
                estimators=estimators,
                label_names=label_names,
                thresholds=chosen_thrs,
                threshold_strategy=chosen_strat,
                neutral_rule=chosen_neutral_rule,
                fallback_rule="argmax",
                zero_positive_labels=zero_pos,
                params={
                    "feature_set": feat_set,
                    "class_weight": spec["class_weight"] or "default",
                    "C": spec["C"],
                    "global_threshold_base": best_global_thr,
                    "vocab_size": int(X_tr.shape[1]),
                    "max_iter": max_iter,
                    "seed": seed,
                },
            )

    assert best_model_obj is not None and best_selection is not None

    # Write experiments.csv
    exp_csv_path = training_dir / "experiments.csv"
    fieldnames = list(experiments[0].keys())
    with exp_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(experiments)

    # Save selected model + config
    joblib.dump(best_model_obj, models_dir / "selected_model.joblib")
    selected_model_config = {
        "model_name": best_model_obj.model_name,
        "params": best_model_obj.params,
        "label_names": label_names,
        "threshold_strategy": best_model_obj.threshold_strategy,
        "thresholds": {label_names[i]: best_model_obj.thresholds[i] for i in range(num_labels)},
        "neutral_rule": best_model_obj.neutral_rule,
        "fallback_rule": best_model_obj.fallback_rule,
        "zero_positive_train_labels": best_model_obj.zero_positive_labels,
        "tokenization_verification": tokenization_checks,
    }
    write_json(models_dir / "selected_model_config.json", selected_model_config)

    # Save selection.json
    selection_payload = {
        "selection_criterion": "Maximize validation micro-F1 with validation macro-F1 as tie-breaker.",
        "per_label_support_cutoff": {
            "min_val_positive_support": MIN_VAL_POS_SUPPORT,
            "min_val_negative_support": MIN_VAL_NEG_SUPPORT,
        },
        "baseline_validation_metrics": base_val_metrics,
        "selected_candidate_id": best_selection["candidate_id"],
        "selected_threshold_strategy": best_model_obj.threshold_strategy,
        "selected_neutral_rule": best_model_obj.neutral_rule,
        "selected_validation_metrics": best_selection["final_validation_metrics"],
        "rationale": (
            f"Candidate `{best_selection['candidate_id']}` with `{best_model_obj.threshold_strategy}` thresholding "
            f"and neutral rule `{best_model_obj.neutral_rule}` achieved the highest validation micro-F1 "
            f"({best_selection['final_validation_metrics']['micro_f1']:.4f}, macro-F1="
            f"{best_selection['final_validation_metrics']['macro_f1']:.4f}), beating the `always_neutral` baseline "
            f"(micro-F1={base_val_metrics['micro_f1']:.4f}, macro-F1={base_val_metrics['macro_f1']:.4f})."
        ),
        "candidates": candidate_records,
    }
    write_json(training_dir / "selection.json", selection_payload)

    # Save effective_config.json
    audit_path = output_dir / "data_audit.json"
    audit_meta = read_json(audit_path) if audit_path.exists() else {}
    effective_config = {
        "environment": get_environment_info(),
        "seed": seed,
        "dataset_revision": split_meta["dataset_revision"],
        "split_identity": split_meta["split_identity"],
        "subset_spec": split_meta["subset_spec"],
        "final_split_sizes": split_meta["final_sizes"],
        "rare_labels": split_meta["rare_labels"],
        "rare_label_definition": audit_meta.get("rare_label_definition", {}),
        "label_names": label_names,
        "baseline_model_path": "models/baseline.joblib",
        "selected_model_path": "models/selected_model.joblib",
        "selected_model_config": selected_model_config,
        "locked_for_evaluation": True,
    }
    write_json(output_dir / "effective_config.json", effective_config)

    return selection_payload
