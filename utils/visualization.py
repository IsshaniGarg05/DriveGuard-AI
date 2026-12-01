"""Charting utilities for EDA, training curves, confusion matrices, and model comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


DARK_BG = "#0B1120"
PANEL_BG = "#111827"
TEXT_COLOR = "#E2E8F0"
ACCENT_CYAN = "#06B6D4"
ACCENT_BLUE = "#3B82F6"


def _apply_dark_style(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.figure.set_facecolor(DARK_BG)
    ax.set_title(title, color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)


def plot_class_distribution(
    counts: Dict[str, int],
    title: str,
    save_path: Path,
) -> Path:
    """Plot horizontal bar chart of class sample counts."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(counts.keys())
    values = list(counts.values())

    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(labels))))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=ACCENT_CYAN, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Images")
    _apply_dark_style(ax, title)
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#94A3B8")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}",
            va="center",
            color=TEXT_COLOR,
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    return save_path


def plot_sample_grid(
    image_paths_by_class: Dict[str, List[Path]],
    title: str,
    save_path: Path,
    samples_per_class: int = 3,
) -> Path:
    """Save a grid displaying sample images from each class."""
    import cv2

    save_path.parent.mkdir(parents=True, exist_ok=True)
    classes = list(image_paths_by_class.keys())
    rows = len(classes)
    cols = samples_per_class

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, max(3.0, rows * 2.3)))
    fig.set_facecolor(DARK_BG)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, cls_name in enumerate(classes):
        paths = image_paths_by_class[cls_name][:cols]
        for c in range(cols):
            ax = axes[r, c]
            ax.set_facecolor(PANEL_BG)
            ax.set_xticks([])
            ax.set_yticks([])
            if c < len(paths):
                img = cv2.imread(str(paths[c]))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax.imshow(img_rgb)
            if c == 0:
                ax.set_ylabel(
                    cls_name,
                    color=TEXT_COLOR,
                    fontsize=9,
                    rotation=0,
                    labelpad=65,
                    va="center",
                )

    fig.suptitle(title, color=TEXT_COLOR, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140, facecolor=DARK_BG)
    plt.close(fig)
    return save_path


def plot_training_history(
    history: Dict[str, List[float]],
    title: str,
    save_path: Path,
) -> Path:
    """Plot training and validation accuracy and loss curves."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("loss", [])) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.set_facecolor(DARK_BG)

    ax1.plot(epochs, history.get("accuracy", []), label="Train Accuracy", color=ACCENT_CYAN, lw=2)
    if "val_accuracy" in history:
        ax1.plot(epochs, history["val_accuracy"], label="Val Accuracy", color=ACCENT_BLUE, lw=2, linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(facecolor=PANEL_BG, edgecolor="#334155", labelcolor=TEXT_COLOR)
    ax1.grid(alpha=0.25, linestyle="--", color="#94A3B8")
    _apply_dark_style(ax1, f"{title} - Accuracy")

    ax2.plot(epochs, history.get("loss", []), label="Train Loss", color="#F59E0B", lw=2)
    if "val_loss" in history:
        ax2.plot(epochs, history["val_loss"], label="Val Loss", color="#EF4444", lw=2, linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend(facecolor=PANEL_BG, edgecolor="#334155", labelcolor=TEXT_COLOR)
    ax2.grid(alpha=0.25, linestyle="--", color="#94A3B8")
    _apply_dark_style(ax2, f"{title} - Loss")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    return save_path


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    class_names: List[str],
    title: str,
    save_path: Path,
) -> Path:
    """Render and save a confusion matrix heatmap."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=float)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums != 0)

    n = len(class_names)
    fig_size = (max(6, n * 0.9), max(5, n * 0.75))
    fig, ax = plt.subplots(figsize=fig_size)
    fig.set_facecolor(DARK_BG)

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(n):
        for j in range(n):
            annot[i, j] = f"{int(cm_arr[i, j])}\n({cm_norm[i, j]*100:.1f}%)"

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_xlabel("Predicted Label", color=TEXT_COLOR)
    ax.set_ylabel("True Label", color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    return save_path


def plot_model_comparison(
    comparison_rows: List[Dict[str, object]],
    title: str,
    save_path: Path,
) -> Path:
    """Compare models across Accuracy, Precision, Recall, and F1-score."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model_names = [str(r["model_name"]) for r in comparison_rows]
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#06B6D4", "#3B82F6", "#10B981", "#8B5CF6"]

    x = np.arange(len(model_names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 2.8), 5))
    fig.set_facecolor(DARK_BG)

    for idx, (m, lbl, col) in enumerate(zip(metrics, labels, colors)):
        vals = [float(r.get(m, 0.0) or 0.0) for r in comparison_rows]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=lbl, color=col, alpha=0.9)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                color=TEXT_COLOR,
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.legend(facecolor=PANEL_BG, edgecolor="#334155", labelcolor=TEXT_COLOR)
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94A3B8")
    _apply_dark_style(ax, title)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    return save_path
