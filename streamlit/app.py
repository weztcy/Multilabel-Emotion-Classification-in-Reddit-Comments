"""Streamlit application for GoEmotions Multilabel Emotion Classification."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_SITE = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
for _p in (str(PROJECT_ROOT), str(VENV_SITE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.features import reddit_tokenize  # noqa: E402
from src.predict import EmotionPredictor  # noqa: E402
from src.utils import read_json  # noqa: E402


st.set_page_config(
    page_title="GoEmotions Reddit | Multilabel Emotion Classification",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRESET_COMMENTS: dict[str, str] = {
    "Multi-emosi (Excited + Nervousness)": "I am excited about the trip but nervous about flying.",
    "Terima kasih & Kekaguman": "Thank you so much for taking the time to help me fix this issue, I truly appreciate it!",
    "Komentar Informal + Emoji": "Wait, how did you pull that off?? Honestly amazed and a bit curious lol 😂",
    "Netral / Informatif": "The meeting starts at 3 PM in conference room B on the second floor.",
    "Sedih / Kecewa": "I can't believe they canceled the concert again!! So angry and disappointed right now :(",
}

DEFAULT_BATCH_JSONL = (
    '{"text": "I am excited about the trip but nervous about flying."}\n'
    '{"text": "Thank you so much for your help!"}'
)


@st.cache_resource(show_spinner="Memuat model klasifikasi emosi GoEmotions...")
def get_predictor() -> EmotionPredictor:
    return EmotionPredictor(PROJECT_ROOT)


@st.cache_data
def load_artifacts() -> dict[str, Any]:
    eff_cfg = read_json(PROJECT_ROOT / "effective_config.json") if (PROJECT_ROOT / "effective_config.json").exists() else {}
    final = read_json(PROJECT_ROOT / "metrics" / "final.json") if (PROJECT_ROOT / "metrics" / "final.json").exists() else {}
    audit = read_json(PROJECT_ROOT / "data_audit.json") if (PROJECT_ROOT / "data_audit.json").exists() else {}
    exp_path = PROJECT_ROOT / "training" / "experiments.csv"
    exp_df = pd.read_csv(exp_path) if exp_path.exists() else pd.DataFrame()
    return {
        "eff_cfg": eff_cfg,
        "final": final,
        "audit": audit,
        "experiments": exp_df,
    }


def _plot_top_emotions(
    label_names: list[str],
    all_scores: list[float],
    selected_labels: list[str],
    threshold: float,
):
    pairs = sorted(zip(label_names, all_scores), key=lambda x: x[1], reverse=True)[:12]
    labels = [p[0] for p in pairs]
    scores = [p[1] for p in pairs]
    selected_set = set(selected_labels)
    colors = ["#38bdf8" if lbl in selected_set else "#475569" for lbl in labels]

    fig, ax = plt.subplots(figsize=(6.2, 3.8), facecolor="#11151c")
    ax.set_facecolor("#11151c")
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, scores, color=colors, height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color="#cbd5e1", fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.05)
    ax.axvline(threshold, color="#f59e0b", linestyle="--", linewidth=1.3, label=f"Threshold ({threshold:.2f})")
    ax.grid(axis="x", color="#1e293b", linestyle="-", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, scores):
        ax.text(
            min(val + 0.015, 0.96),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            color="#e2e8f0",
            fontsize=8,
        )

    ax.set_title("Top 12 Emotion Scores (Blue = Selected Output Labels)", color="#f1f5f9", fontsize=9.5, pad=8)
    ax.set_xlabel("Predicted Probability Score", color="#94a3b8", fontsize=8.5)
    ax.tick_params(axis="x", colors="#94a3b8", labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    leg = ax.legend(loc="lower right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8)
    for txt in leg.get_texts():
        txt.set_color("#e2e8f0")
    fig.tight_layout()
    return fig


def _parse_batch_jsonl(raw_text: str) -> tuple[list[dict[str, Any]], str | None]:
    lines = raw_text.splitlines()
    if not lines or not raw_text.strip():
        return [], "ERROR: Input JSONL kosong (0 baris)."

    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            return [], f"ERROR: Baris {line_no}: baris kosong tidak diizinkan pada input JSONL."
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return [], f"ERROR: Baris {line_no}: JSON tidak valid ({exc.msg})."
        if not isinstance(obj, dict):
            return [], f"ERROR: Baris {line_no}: skema salah — setiap baris harus berupa objek JSON."
        if "text" not in obj:
            return [], f"ERROR: Baris {line_no}: skema salah — field wajib 'text' tidak ditemukan."
        if not isinstance(obj["text"], str):
            return [], f"ERROR: Baris {line_no}: skema salah — field 'text' harus bertipe string."
        if not obj["text"].strip():
            return [], f"ERROR: Baris {line_no}: input kosong — field 'text' tidak boleh kosong atau spasi saja."
        records.append(obj)
    return records, None


def render_inference_page(artifacts: dict[str, Any]) -> None:
    st.title("Prediksi Emosi Multilabel Komentar Reddit")
    st.caption("Menggunakan model, tokenizer, ambang, dan aturan decoding tersimpan dari pipeline GoEmotions.")

    eff_cfg = artifacts["eff_cfg"]
    sel_cfg = eff_cfg.get("selected_model_config", {})
    params = sel_cfg.get("params", {})
    thr_val = float(params.get("global_threshold_base", 0.26))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Terpilih", "OvR LogReg (C=2)")
    c2.metric("Strategi Ambang", f"Global ({thr_val:.2f})")
    c3.metric("Aturan Neutral", "Co-occurrence")
    c4.metric("Fallback Kosong", str(sel_cfg.get("fallback_rule", "argmax")))

    st.caption(
        f"ID Model: `{sel_cfg.get('model_name', 'logreg_w12_char35_default_C2')}` | "
        f"Fitur: `word (1,2) + char_wb (3,5)` | "
        f"Strategi: `{sel_cfg.get('threshold_strategy', 'global_sweep')}` | "
        f"Aturan neutral: `{sel_cfg.get('neutral_rule', 'allow_cooccurrence')}`"
    )

    st.subheader("Uji Komentar Tunggal")
    if "comment_input" not in st.session_state:
        st.session_state["comment_input"] = PRESET_COMMENTS["Multi-emosi (Excited + Nervousness)"]

    btn_cols = st.columns(5)
    for col, (label, txt) in zip(btn_cols, PRESET_COMMENTS.items()):
        if col.button(label, use_container_width=True):
            st.session_state["comment_input"] = txt

    with st.container(border=True):
        comment = st.text_area(
            "Masukkan komentar berbahasa Inggris:",
            key="comment_input",
            height=90,
        )
        st.button("Prediksi Emosi", type="primary")

    predictor = get_predictor()

    st.subheader("Hasil Prediksi")
    if not comment or not comment.strip():
        st.error("Validation error: Komentar input tidak boleh kosong atau hanya berisi spasi.")
    else:
        res = predictor.predict_one(comment)
        tokens = reddit_tokenize(comment)

        col_l, col_r = st.columns([1.25, 1.0])
        with col_l:
            label_parts = [f"`{lbl}` **({res['scores'][lbl]:.3f})**" for lbl in res["labels"]]
            st.markdown("**Label Terprediksi:** " + " ".join(label_parts))
            if res["fallback_applied"]:
                st.warning(
                    f"Tidak ada label melebihi ambang ({thr_val:.2f}); fallback `{predictor.fallback_rule}` diterapkan."
                )
            else:
                st.success(f"{len(res['labels'])} label aktif melebihi ambang keputusan ({thr_val:.2f}).")

            fig = _plot_top_emotions(predictor.label_names, res["all_scores"], res["labels"], thr_val)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col_r:
            st.markdown("**Verifikasi Tokenisasi (Negasi, Tanda Baca, Emoji)**")
            if tokens:
                st.markdown(" ".join(f"`{tok}`" for tok in tokens))
            else:
                st.caption("_Tidak ada token terekstrak._")

            st.markdown("**Keluaran JSON Sesuai Kontrak CLI**")
            st.json(
                {
                    "text": res["text"],
                    "labels": res["labels"],
                    "scores": res["scores"],
                    "fallback_applied": res["fallback_applied"],
                    "model": res["model"],
                }
            )

    st.divider()
    st.subheader("Uji Validasi Batch JSONL (Opsional)")
    if "batch_emotion_jsonl" not in st.session_state:
        st.session_state["batch_emotion_jsonl"] = DEFAULT_BATCH_JSONL

    batch_raw = st.text_area(
        "Tempel baris JSONL (masing-masing objek wajib memiliki field `text` string non-kosong):",
        key="batch_emotion_jsonl",
        height=90,
    )
    if st.button("Jalankan Validasi & Prediksi Batch"):
        records, err = _parse_batch_jsonl(batch_raw)
        if err:
            st.error(err)
        else:
            preds = predictor.predict_batch([r["text"] for r in records])
            batch_rows = [
                {
                    "Baris": i + 1,
                    "Teks": p["text"],
                    "Label": ", ".join(p["labels"]),
                    "Fallback": p["fallback_applied"],
                    "Top Skor": max(p["scores"].values()) if p["scores"] else 0.0,
                }
                for i, p in enumerate(preds)
            ]
            st.dataframe(pd.DataFrame(batch_rows), use_container_width=True, hide_index=True)


def render_evaluation_page(artifacts: dict[str, Any]) -> None:
    st.title("Evaluasi Model & Perbandingan Eksperimen")

    final = artifacts["final"]
    eff_cfg = artifacts["eff_cfg"]
    exp_df = artifacts["experiments"]

    sel_name = final.get("selected_model_name", "logreg_w12_char35_default_C2")
    base_name = final.get("baseline_model_name", "baseline_always_neutral")
    models_dict = final.get("models", {})
    sel_res = models_dict.get(sel_name, {})
    base_res = models_dict.get(base_name, {})
    sel_all = sel_res.get("overall", {})
    base_all = base_res.get("overall", {})
    comp = final.get("comparison", {})

    st.caption(
        f"Split Evaluasi: `test` (`n = {int(final.get('num_test_examples', 5427)):,}`) | "
        f"Split ID: `{final.get('split_identity', eff_cfg.get('split_identity', ''))}` | "
        f"Seed: `{final.get('seed', 42)}`"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Test Micro-F1",
        f"{float(sel_all.get('micro_f1', 0.0)):.4f}",
        delta=f"{float(comp.get('micro_f1_delta', 0.0)):+.4f} vs baseline",
    )
    m2.metric(
        "Test Macro-F1",
        f"{float(sel_all.get('macro_f1', 0.0)):.4f}",
        delta=f"{float(comp.get('macro_f1_delta', 0.0)):+.4f} vs baseline",
    )
    m3.metric(
        "Subset Accuracy",
        f"{float(sel_all.get('subset_accuracy', 0.0)):.4f}",
        delta=f"{float(comp.get('subset_accuracy_delta', 0.0)):+.4f} vs baseline",
    )
    m4.metric(
        "Rata-rata Label Prediksi",
        f"{float(sel_all.get('avg_predicted_labels', 0.0)):.4f}",
        delta=f"Baseline: {float(base_all.get('avg_predicted_labels', 1.0)):.1f}",
    )

    st.subheader("Performa Subset: Single-Label vs Multi-Label vs Label Langka (Test)")
    sel_single = sel_res.get("single_label_subset", {})
    base_single = base_res.get("single_label_subset", {})
    sel_multi = sel_res.get("multi_label_subset", {})
    base_multi = base_res.get("multi_label_subset", {})
    sel_rare = sel_res.get("rare_labels_summary", {})
    base_rare = base_res.get("rare_labels_summary", {})

    subset_rows = [
        {
            "Kelompok": "Keseluruhan Test",
            "Jumlah": int(final.get("num_test_examples", 5427)),
            "Baseline Micro-F1": f"{float(base_all.get('micro_f1', 0.0)):.4f}",
            "Model Micro-F1": f"{float(sel_all.get('micro_f1', 0.0)):.4f}",
            "Model Macro-F1": f"{float(sel_all.get('macro_f1', 0.0)):.4f}",
            "Model Subset Acc": f"{float(sel_all.get('subset_accuracy', 0.0)):.4f}",
        },
        {
            "Kelompok": "Single-Label (1 emosi)",
            "Jumlah": int(sel_single.get("num_examples", 4590)),
            "Baseline Micro-F1": f"{float(base_single.get('micro_f1', 0.0)):.4f}",
            "Model Micro-F1": f"{float(sel_single.get('micro_f1', 0.0)):.4f}",
            "Model Macro-F1": f"{float(sel_single.get('macro_f1', 0.0)):.4f}",
            "Model Subset Acc": f"{float(sel_single.get('subset_accuracy', 0.0)):.4f}",
        },
        {
            "Kelompok": "Multi-Label (>= 2 emosi)",
            "Jumlah": int(sel_multi.get("num_examples", 837)),
            "Baseline Micro-F1": f"{float(base_multi.get('micro_f1', 0.0)):.4f}",
            "Model Micro-F1": f"{float(sel_multi.get('micro_f1', 0.0)):.4f}",
            "Model Macro-F1": f"{float(sel_multi.get('macro_f1', 0.0)):.4f}",
            "Model Subset Acc": f"{float(sel_multi.get('subset_accuracy', 0.0)):.4f}",
        },
        {
            "Kelompok": "Label Langka (train < 500)",
            "Jumlah": int(sel_rare.get("total_test_support", 93)),
            "Baseline Micro-F1": f"{float(base_rare.get('group_micro_f1', 0.0)):.4f}",
            "Model Micro-F1": f"{float(sel_rare.get('group_micro_f1', 0.0)):.4f}",
            "Model Macro-F1": f"{float(sel_rare.get('group_macro_f1', 0.0)):.4f}",
            "Model Subset Acc": "",
        },
    ]
    st.dataframe(pd.DataFrame(subset_rows), use_container_width=True, hide_index=True)

    st.subheader("Visualisasi Evaluasi Test")
    vc1, vc2 = st.columns(2)
    fig4 = PROJECT_ROOT / "figures" / "04_test_emotion_f1.png"
    fig2 = PROJECT_ROOT / "figures" / "02_labels_per_comment.png"
    with vc1:
        if fig4.exists():
            st.image(str(fig4), caption="F1 Per Label pada Test Split", use_container_width=True)
    with vc2:
        if fig2.exists():
            st.image(str(fig2), caption="Distribusi Jumlah Label per Komentar (Test)", use_container_width=True)

    st.subheader("Log Eksperimen Validasi (`experiments.csv`)")
    if not exp_df.empty:
        disp_exp = pd.DataFrame(
            {
                "Eksperimen": exp_df["experiment_id"],
                "Fitur": exp_df["feature_set"],
                "Bobot": exp_df["class_weight"],
                "C": exp_df["C"].map(lambda v: "" if pd.isna(v) or str(v) == "" else f"{float(v):.4f}"),
                "Strategi Ambang": exp_df["threshold_strategy"],
                "Ambang Global": exp_df["global_threshold"].map(
                    lambda v: "" if pd.isna(v) or str(v) == "" else f"{float(v):.4f}"
                ),
                "Val Micro-F1": exp_df["val_micro_f1"].map(lambda v: f"{float(v):.4f}"),
                "Val Macro-F1": exp_df["val_macro_f1"].map(lambda v: f"{float(v):.4f}"),
                "Val Subset Acc": exp_df["val_subset_accuracy"].map(lambda v: f"{float(v):.4f}"),
            }
        )
        st.table(disp_exp, hide_index=True)

    st.subheader("Metrik Lengkap 28 Emosi pada Test Split")
    per_label = sel_res.get("per_label", [])
    if per_label:
        sorted_pl = sorted(per_label, key=lambda r: float(r.get("f1", 0.0)), reverse=True)
        pl_df = pd.DataFrame(
            [
                {
                    "Label": r["label"],
                    "Support": int(r["support"]),
                    "Prediksi": int(r["predicted_count"]),
                    "Precision": f"{float(r['precision']):.4f}",
                    "Recall": f"{float(r['recall']):.4f}",
                    "F1": f"{float(r['f1']):.4f}",
                }
                for r in sorted_pl
            ]
        )
        st.dataframe(pl_df, use_container_width=True, hide_index=True, height=1020)


def render_audit_page(artifacts: dict[str, Any]) -> None:
    st.title("Audit Data, Kebocoran Split & Analisis Kesalahan")

    audit = artifacts["audit"]
    final = artifacts["final"]
    raw_a = audit.get("raw_audit", {})
    raw_s = audit.get("raw_stats", {})
    fin_sizes = audit.get("final_sizes", {})
    fin_stats = audit.get("final_stats", {})
    excl = audit.get("exclusions_by_split", {})
    overlaps = audit.get("cross_split_overlaps", {})

    raw_tr = int(raw_a.get("train", {}).get("raw_rows", 43410))
    raw_va = int(raw_a.get("validation", {}).get("raw_rows", 5426))
    raw_te = int(raw_a.get("test", {}).get("raw_rows", 5427))
    fin_tr = int(fin_sizes.get("train", 43166))
    fin_va = int(fin_sizes.get("validation", 5414))
    fin_te = int(fin_sizes.get("test", 5427))

    tt_ov = overlaps.get("train_test", {})
    ov_keys = int(tt_ov.get("shared_normalized_keys", 37))
    ov_tr_rows = int(tt_ov.get("rows_in_first_split", 99))

    st.subheader("Ringkasan Audit & Pembersihan Kebocoran Split")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Train Akhir", f"{fin_tr:,}", delta=f"Awal: {raw_tr:,}")
    m2.metric("Validation Akhir", f"{fin_va:,}", delta=f"Awal: {raw_va:,}")
    m3.metric("Test Resmi (Utuh)", f"{fin_te:,}", delta="0 baris dibuang")
    m4.metric("Overlap Train-Test (Norm)", f"{ov_keys}", delta=f"{ov_tr_rows} baris train dibuang")

    split_rows = []
    for sp in ("train", "validation", "test"):
        sp_raw = int(raw_a.get(sp, {}).get("raw_rows", 0))
        sp_excl = excl.get(sp, {})
        sp_fin = int(fin_sizes.get(sp, 0))
        sp_multi = int(fin_stats.get(sp, {}).get("multi_label_rows", raw_s.get(sp, {}).get("multi_label_rows", 0)))
        split_rows.append(
            {
                "Split": sp,
                "Awal": sp_raw,
                "Overlap Test": int(sp_excl.get("cross_split_overlap_test", 0)),
                "Overlap Val": int(sp_excl.get("cross_split_overlap_validation", 0)),
                "Duplikat Identik": int(sp_excl.get("train_duplicate_identical_labels", 0)),
                "Akhir": sp_fin,
                "Multi-Label Akhir": sp_multi,
            }
        )
    st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)

    st.subheader("Distribusi Label & Kemunculan Bersama (Train Tersaring)")
    fc1, fc2 = st.columns(2)
    fig1 = PROJECT_ROOT / "figures" / "01_emotion_frequency.png"
    fig3 = PROJECT_ROOT / "figures" / "03_emotion_cooccurrence.png"
    with fc1:
        if fig1.exists():
            st.image(str(fig1), caption="Frekuensi 28 Emosi pada Train Tersaring", use_container_width=True)
    with fc2:
        if fig3.exists():
            st.image(str(fig3), caption="Heatmap Co-occurrence Antarlabel (Train)", use_container_width=True)

    st.subheader("Pola Kesalahan Terbesar pada Test Split")
    sel_name = final.get("selected_model_name", "logreg_w12_char35_default_C2")
    err_ana = final.get("models", {}).get(sel_name, {}).get("error_analysis", {})

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        st.markdown("**Top Label Ekstra (False Positive)**")
        fp_list = err_ana.get("top_extra_predicted_labels", [])[:8]
        if fp_list:
            st.dataframe(
                pd.DataFrame([{"Label": x["label"], "FP": int(x["false_positives"])} for x in fp_list]),
                use_container_width=True,
                hide_index=True,
            )
    with ec2:
        st.markdown("**Top Label Terlewat (False Negative)**")
        fn_list = err_ana.get("top_missed_labels", [])[:8]
        if fn_list:
            st.dataframe(
                pd.DataFrame([{"Label": x["label"], "FN": int(x["false_negatives"])} for x in fn_list]),
                use_container_width=True,
                hide_index=True,
            )
    with ec3:
        st.markdown("**Pasangan Tertukar Terbanyak**")
        pair_list = err_ana.get("top_confused_pairs", [])[:8]
        if pair_list:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Target Terlewat": x["true_missed"],
                            "Prediksi Ekstra": x["predicted_extra"],
                            "Jumlah": int(x["count"]),
                        }
                        for x in pair_list
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("Contoh Pemeriksaan Kualitatif (Test Split)")
    examples = err_ana.get("inspection_examples", [])
    for ex in examples:
        with st.container(border=True):
            st.markdown(f"**Kategori:** `{ex['category']}` | **ID:** `{ex['example_id']}`")
            st.write(ex["text"])
            tgt_str = ", ".join(f"`{t}`" for t in ex.get("target_labels", []))
            pred_str = ", ".join(f"`{p}`" for p in ex.get("predicted_labels", []))
            top5_str = ", ".join(f"{item['label']} ({float(item['score']):.3f})" for item in ex.get("top_5_scores", []))
            st.markdown(f"- **Target:** {tgt_str} | **Prediksi:** {pred_str} | **Top-5 Skor:** {top5_str}")


def main() -> None:
    artifacts = load_artifacts()
    page = st.sidebar.radio(
        "Navigation",
        options=[
            "💬 Inferensi Emosi",
            "📊 Evaluasi Model",
            "🔍 Audit Data & Error",
        ],
        label_visibility="collapsed",
    )

    if page == "💬 Inferensi Emosi":
        render_inference_page(artifacts)
    elif page == "📊 Evaluasi Model":
        render_evaluation_page(artifacts)
    else:
        render_audit_page(artifacts)


if __name__ == "__main__":
    main()
