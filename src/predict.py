"""Stage `predict`: load saved model artifact and run validated inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from src.utils import PROJECT_ROOT, ensure_dir, read_json, write_jsonl


class EmotionPredictor:
    """Reusable predictor wrapping saved model, thresholds, and decoding config."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        eff_path = output_dir / "effective_config.json"
        if not eff_path.exists():
            raise FileNotFoundError(
                f"Konfigurasi model tidak ditemukan di {eff_path}. Jalankan `train` terlebih dahulu."
            )
        self.effective_config = read_json(eff_path)
        model_path = output_dir / self.effective_config["selected_model_path"]
        if not model_path.exists():
            raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

        self.model = joblib.load(model_path)
        self.label_names: list[str] = list(self.model.label_names)
        self.thresholds: list[float] = list(self.model.thresholds)
        self.neutral_rule: str = self.model.neutral_rule
        self.fallback_rule: str = self.model.fallback_rule

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict emotion labels and scores for a validated batch of non-empty texts."""
        for idx, txt in enumerate(texts, start=1):
            if not isinstance(txt, str) or txt.strip() == "":
                raise ValueError(f"Input ke-{idx}: teks tidak boleh kosong atau non-string.")

        preds, scores, fallbacks = self.model.predict_with_details(texts)
        results: list[dict[str, Any]] = []

        for i, txt in enumerate(texts):
            pred_indices = [j for j in range(len(self.label_names)) if preds[i, j] == 1]
            pred_indices.sort(key=lambda j: (-float(scores[i, j]), j))
            labels = [self.label_names[j] for j in pred_indices]
            selected_scores = {self.label_names[j]: round(float(scores[i, j]), 6) for j in pred_indices}
            results.append(
                {
                    "text": txt,
                    "labels": labels,
                    "scores": selected_scores,
                    "fallback_applied": bool(fallbacks[i]),
                    "model": self.model.model_name,
                    "all_scores": [round(float(s), 6) for s in scores[i]],
                }
            )
        return results

    def predict_one(self, text: str) -> dict[str, Any]:
        """Predict emotion labels and scores for a single comment."""
        if not isinstance(text, str) or text.strip() == "":
            raise ValueError("Komentar input tidak boleh kosong atau hanya berisi spasi.")
        return self.predict_batch([text])[0]


def validate_and_load_jsonl(input_path: Path) -> list[dict[str, Any]]:
    """Validate each line of a JSONL inference file, reporting line number and cause on error."""
    if not input_path.exists():
        raise FileNotFoundError(f"File input inferensi tidak ditemukan: {input_path}")

    records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    if not lines:
        raise ValueError(f"File input kosong (0 baris): {input_path}")

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            raise ValueError(f"Baris {line_no}: baris kosong tidak diizinkan pada input JSONL.")
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Baris {line_no}: JSON tidak valid ({exc.msg}).") from exc

        if not isinstance(obj, dict):
            raise ValueError(f"Baris {line_no}: skema salah — setiap baris harus berupa objek JSON.")
        if "text" not in obj:
            raise ValueError(f"Baris {line_no}: skema salah — field wajib 'text' tidak ditemukan.")
        if not isinstance(obj["text"], str):
            raise ValueError(f"Baris {line_no}: skema salah — field 'text' harus bertipe string.")
        if obj["text"].strip() == "":
            raise ValueError(f"Baris {line_no}: input kosong — field 'text' tidak boleh kosong atau spasi saja.")
        records.append(obj)

    return records


def run_predict(
    output_dir: Path,
    input_path: str | Path,
    output_path: str | Path,
) -> list[dict[str, Any]]:
    """Run batch inference from saved model artifacts on a validated JSONL input file."""
    in_p = Path(input_path)
    if not in_p.is_absolute():
        in_p = PROJECT_ROOT / in_p
    out_p = Path(output_path)
    if not out_p.is_absolute():
        out_p = PROJECT_ROOT / out_p

    records = validate_and_load_jsonl(in_p)
    predictor = EmotionPredictor(output_dir)
    predictions = predictor.predict_batch([r["text"] for r in records])

    # Preserve optional input id if provided
    for rec, pred in zip(records, predictions):
        if "id" in rec:
            pred["id"] = rec["id"]

    ensure_dir(out_p.parent)
    write_jsonl(out_p, predictions)
    return predictions
