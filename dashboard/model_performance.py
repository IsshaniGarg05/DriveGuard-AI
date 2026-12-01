"""Page 5: Model Performance Evaluation, Comparison, and Grad-CAM Explainability."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    CONFUSION_MATRICES_DIR,
    DISTRACTION_IMG_SIZE,
    DISTRACTION_MODEL_PATH,
    EYE_IMG_SIZE,
    EYE_STATE_MODEL_PATH,
    GRAPHS_DIR,
    MODEL_METADATA_PATH,
    PROCESSED_DATA_DIR,
    STATE_FARM_CLASSES,
    YAWNING_IMG_SIZE,
    YAWNING_MODEL_PATH,
)
from dashboard.theme import render_disclaimer, render_kpi_card
from utils.gradcam import compute_gradcam_heatmap, overlay_gradcam
from utils.metrics import load_model_metadata


def _render_task_section(task_key: str, title: str, task_info: Dict[str, Any]) -> None:
    st.subheader(title)
    if not task_info or task_info.get("status") != "Trained":
        st.warning(
            f"No trained experiment found for **{title}**. "
            "Run the corresponding script under `training/` once the dataset is available."
        )
        return

    best_arch = task_info.get("best_architecture", "N/A")
    m = task_info.get("test_metrics", {})
    splits = task_info.get("split_counts", {})

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Best Model", str(best_arch), f"Split: {splits.get('train',0)}/{splits.get('val',0)}/{splits.get('test',0)}")
    with k2:
        render_kpi_card("Test Accuracy", f"{m.get('accuracy', 0)*100:.2f}%", f"N={m.get('num_samples', 0)} test")
    with k3:
        render_kpi_card("Macro F1-Score", f"{m.get('f1_macro', 0):.4f}", f"Precision: {m.get('precision_macro', 0):.4f}")
    with k4:
        roc_val = m.get("roc_auc")
        render_kpi_card("ROC-AUC", f"{roc_val:.4f}" if roc_val is not None else "N/A", f"Recall: {m.get('recall_macro', 0):.4f}")
    with k5:
        render_kpi_card("Inference Speed", f"{m.get('estimated_fps', 0):.1f} FPS", f"{m.get('mean_latency_ms', 0):.1f} ms/frame")

    # Custom CNN vs MobileNetV2 Comparison Table & Chart
    experiments = task_info.get("experiments", {})
    if experiments:
        comp_rows = []
        for arch_name, exp in experiments.items():
            em = exp.get("metrics", {})
            comp_rows.append(
                {
                    "Architecture": arch_name,
                    "Accuracy": em.get("accuracy"),
                    "Precision": em.get("precision_macro"),
                    "Recall": em.get("recall_macro"),
                    "F1-Score": em.get("f1_macro"),
                    "ROC-AUC": em.get("roc_auc"),
                    "Latency (ms)": em.get("mean_latency_ms"),
                    "Est. FPS": em.get("estimated_fps"),
                }
            )
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        melted = comp_df.melt(
            id_vars="Architecture",
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
            var_name="Metric",
            value_name="Score",
        )
        fig_cmp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Architecture",
            barmode="group",
            title=f"{title}: Custom CNN vs MobileNetV2",
            template="plotly_dark",
            range_y=[0, 1.08],
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

        # Training & Validation Curves
        arch_choice = st.selectbox(f"Inspect Training Curves & Confusion Matrix ({title})", list(experiments.keys()), key=f"sel_{task_key}")
        sel_exp = experiments[arch_choice]
        hist = sel_exp.get("history", {})
        sel_metrics = sel_exp.get("metrics", {})

        c_curve, c_cm = st.columns(2)
        with c_curve:
            if hist.get("loss"):
                epochs = list(range(1, len(hist["loss"]) + 1))
                fig_h = go.Figure()
                fig_h.add_trace(go.Scatter(x=epochs, y=hist.get("accuracy", []), name="Train Acc", line=dict(color="#06B6D4")))
                fig_h.add_trace(go.Scatter(x=epochs, y=hist.get("val_accuracy", []), name="Val Acc", line=dict(color="#3B82F6", dash="dash")))
                fig_h.add_trace(go.Scatter(x=epochs, y=hist.get("loss", []), name="Train Loss", line=dict(color="#F59E0B")))
                fig_h.add_trace(go.Scatter(x=epochs, y=hist.get("val_loss", []), name="Val Loss", line=dict(color="#EF4444", dash="dash")))
                fig_h.update_layout(template="plotly_dark", title=f"{arch_choice} Learning Curves", xaxis_title="Epoch")
                st.plotly_chart(fig_h, use_container_width=True)

        with c_cm:
            cm_arr = np.array(sel_metrics.get("confusion_matrix", []))
            cls_names = sel_metrics.get("class_names", [])
            if cm_arr.size > 0:
                fig_cm = px.imshow(
                    cm_arr,
                    x=cls_names,
                    y=cls_names,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    title=f"{arch_choice} Test Confusion Matrix",
                    template="plotly_dark",
                )
                fig_cm.update_xaxes(title="Predicted")
                fig_cm.update_yaxes(title="True")
                st.plotly_chart(fig_cm, use_container_width=True)


@st.cache_resource
def _load_keras_for_gradcam(model_path_str: str):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path_str, compile=False)


def _render_gradcam_explorer(meta: Dict[str, Any]) -> None:
    st.subheader("Grad-CAM Model Explainability")
    st.caption(
        "Gradient-weighted Class Activation Mapping computed directly from the actual trained Keras model."
    )

    available_models = []
    if DISTRACTION_MODEL_PATH.exists():
        available_models.append(("Distraction Model (10-Class)", "distraction", DISTRACTION_MODEL_PATH, DISTRACTION_IMG_SIZE))
    if EYE_STATE_MODEL_PATH.exists():
        available_models.append(("Eye-State Model (Open/Closed)", "eye_state", EYE_STATE_MODEL_PATH, EYE_IMG_SIZE))
    if YAWNING_MODEL_PATH.exists():
        available_models.append(("Yawning Model (Yawn/Not Yawning)", "yawning", YAWNING_MODEL_PATH, YAWNING_IMG_SIZE))

    if not available_models:
        st.info("Train at least one CNN model to run live Grad-CAM explainability.")
        return

    labels = [m[0] for m in available_models]
    chosen_label = st.selectbox("Select Trained Model for Grad-CAM", labels)
    _, task_key, model_path, img_size = available_models[labels.index(chosen_label)]

    task_meta = meta.get(task_key, {})
    class_names: List[str] = task_meta.get("class_names", [])

    source_opt = st.radio("Image Source", ["Sample from Held-Out Test Set", "Upload Image"], horizontal=True)
    bgr_img = None
    true_label_txt = "Uploaded Image"

    if source_opt == "Sample from Held-Out Test Set":
        test_csv = PROCESSED_DATA_DIR / task_key / "test.csv"
        if test_csv.exists():
            test_df = pd.read_csv(test_csv)
            if not test_df.empty:
                sample_idx = st.slider("Test Sample Index", 0, len(test_df) - 1, 0)
                row = test_df.iloc[sample_idx]
                bgr_img = cv2.imread(str(row["filepath"]))
                true_label_txt = str(row.get("class_name", row.get("label_idx", "")))
        else:
            st.warning(f"Test split manifest not found at {test_csv}")
    else:
        up = st.file_uploader("Upload an image for Grad-CAM", type=["jpg", "jpeg", "png"])
        if up is not None:
            file_bytes = np.asarray(bytearray(up.read()), dtype=np.uint8)
            bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if bgr_img is None:
        return

    model = _load_keras_for_gradcam(str(model_path))
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, img_size, interpolation=cv2.INTER_AREA)
    batch = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)

    heatmap, pred_idx, conf = compute_gradcam_heatmap(model, batch)
    pred_name = class_names[pred_idx] if pred_idx < len(class_names) else f"Class {pred_idx}"
    hm_bgr, overlay_bgr = overlay_gradcam(bgr_img, heatmap)

    st.markdown(
        f"**Ground Truth:** `{true_label_txt}` &nbsp;|&nbsp; "
        f"**Model Prediction:** `{pred_name}` &nbsp;|&nbsp; "
        f"**Confidence:** `{conf * 100:.2f}%`"
    )

    c1, c2, c3 = st.columns(3)
    c1.image(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB), caption="Original Image", use_container_width=True)
    c2.image(cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB), caption="Grad-CAM Heatmap", use_container_width=True)
    c3.image(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB), caption=f"Overlay ({pred_name}: {conf*100:.1f}%)", use_container_width=True)


def render_model_performance() -> None:
    st.title("Model Performance & Explainability")
    st.caption("Experimental metrics measured on held-out test splits plus Grad-CAM visual explanations.")

    meta = load_model_metadata(MODEL_METADATA_PATH)
    _render_task_section("eye_state", "Eye-State Classification (Open vs Closed)", meta.get("eye_state", {}))
    st.divider()
    _render_task_section("yawning", "Yawning Classification (Yawning vs Not Yawning)", meta.get("yawning", {}))
    st.divider()
    _render_task_section("distraction", "Distraction Classification (State Farm 10-Class)", meta.get("distraction", {}))
    st.divider()
    _render_gradcam_explorer(meta)

    # EDA Plots Section
    eda_imgs = sorted(GRAPHS_DIR.glob("*distribution*.png")) + sorted(GRAPHS_DIR.glob("*samples*.png"))
    if eda_imgs:
        with st.expander("Dataset EDA Visuals (Generated During Preprocessing)", expanded=False):
            cols = st.columns(2)
            for i, img_p in enumerate(eda_imgs):
                cols[i % 2].image(str(img_p), caption=img_p.stem.replace("_", " ").title(), use_container_width=True)

    render_disclaimer()
