"""Main CLI entrypoint for the Multilabel Emotion Classification pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.evaluate import run_evaluate
from src.modeling import run_train
from src.predict import run_predict
from src.prepare import run_prepare
from src.utils import resolve_output_dir


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI parser with subcommands prepare, train, evaluate, predict."""
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Pipeline Klasifikasi Emosi Multilabel pada Komentar Reddit (GoEmotions).",
    )
    parser.add_argument(
        "--output-dir",
        dest="global_output_dir",
        default=None,
        help="Direktori keluaran eksperimen atau smoke run (default: outputs).",
    )

    sub_common = argparse.ArgumentParser(add_help=False)
    sub_common.add_argument(
        "--output-dir",
        dest="sub_output_dir",
        default=None,
        help="Direktori keluaran eksperimen atau smoke run (default: outputs).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = subparsers.add_parser(
        "prepare",
        parents=[sub_common],
        help="Muat dataset lokal, audit kebocoran/duplikasi, dan simpan pembagian split.",
    )
    p_prep.add_argument("--seed", type=int, default=42, help="Random seed deterministik (default: 42).")
    p_prep.add_argument(
        "--smoke",
        action="store_true",
        help="Gunakan subset kecil deterministik (1000 train, 300 validation, 300 test) untuk smoke run.",
    )
    p_prep.add_argument("--max-train-rows", type=int, default=None, help="Batas maksimum baris train.")
    p_prep.add_argument("--max-val-rows", type=int, default=None, help="Batas maksimum baris validation.")
    p_prep.add_argument("--max-test-rows", type=int, default=None, help="Batas maksimum baris test.")

    # train
    p_train = subparsers.add_parser(
        "train",
        parents=[sub_common],
        help="Latih baseline dan kandidat model OvR Logistic Regression serta tuning ambang.",
    )
    p_train.add_argument("--seed", type=int, default=42, help="Random seed pelatihan (default: 42).")
    p_train.add_argument("--max-iter", type=int, default=1000, help="Iterasi maksimum LogisticRegression.")

    # evaluate
    subparsers.add_parser(
        "evaluate",
        parents=[sub_common],
        help="Evaluasi baseline dan model terpilih pada split test terkunci.",
    )

    # predict
    p_pred = subparsers.add_parser(
        "predict",
        parents=[sub_common],
        help="Jalankan inferensi batch dari model tersimpan pada input JSONL.",
    )
    p_pred.add_argument("--input", required=True, help="Path file JSONL input.")
    p_pred.add_argument("--output", required=True, help="Path file JSONL output.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    raw_out = getattr(args, "sub_output_dir", None) or getattr(args, "global_output_dir", None) or "outputs"
    output_dir: Path = resolve_output_dir(raw_out)

    if args.command == "prepare":
        audit = run_prepare(
            output_dir=output_dir,
            seed=args.seed,
            smoke=args.smoke,
            max_train_rows=args.max_train_rows,
            max_val_rows=args.max_val_rows,
            max_test_rows=args.max_test_rows,
        )
        print(
            json.dumps(
                {
                    "stage": "prepare",
                    "output_dir": str(output_dir),
                    "seed": args.seed,
                    "split_identity": audit["split_identity"],
                    "final_sizes": audit["final_sizes"],
                    "zero_positive_train_labels": audit["zero_positive_train_labels"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        selection = run_train(
            output_dir=output_dir,
            seed=args.seed,
            max_iter=args.max_iter,
        )
        print(
            json.dumps(
                {
                    "stage": "train",
                    "output_dir": str(output_dir),
                    "selected_candidate_id": selection["selected_candidate_id"],
                    "selected_threshold_strategy": selection["selected_threshold_strategy"],
                    "selected_neutral_rule": selection["selected_neutral_rule"],
                    "selected_validation_metrics": selection["selected_validation_metrics"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "evaluate":
        final_metrics = run_evaluate(output_dir=output_dir)
        sel_name = final_metrics["selected_model_name"]
        base_name = final_metrics["baseline_model_name"]
        print(
            json.dumps(
                {
                    "stage": "evaluate",
                    "output_dir": str(output_dir),
                    "split": final_metrics["split"],
                    "num_test_examples": final_metrics["num_test_examples"],
                    "baseline": final_metrics["models"][base_name]["overall"],
                    "selected_model": {
                        "name": sel_name,
                        **final_metrics["models"][sel_name]["overall"],
                    },
                    "comparison": final_metrics["comparison"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict":
        preds = run_predict(output_dir=output_dir, input_path=args.input, output_path=args.output)
        print(
            json.dumps(
                {
                    "stage": "predict",
                    "output_dir": str(output_dir),
                    "num_predictions": len(preds),
                    "output_file": args.output,
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
