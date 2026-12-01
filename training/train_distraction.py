"""Train and compare Custom CNN vs MobileNetV2 for 10-class State Farm Distraction."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import tensorflow as tf

from config import (
    CONFUSION_MATRICES_DIR,
    DISTRACTION_IMG_SIZE,
    DISTRACTION_MODEL_PATH,
    GRAPHS_DIR,
    MODEL_METADATA_PATH,
    PROCESSED_DATA_DIR,
    SEED,
    STATE_FARM_CLASSES,
    STATE_FARM_CLASS_CODES,
)
from training.dataset_manager import compute_balanced_class_weights, prepare_state_farm_dataset
from training.model_builders import (
    build_custom_cnn,
    build_mobilenetv2,
    make_callbacks,
    make_tf_dataset,
    merge_histories,
)
from utils.metrics import (
    benchmark_keras_latency,
    compute_classification_metrics,
    load_model_metadata,
    save_model_metadata,
)
from utils.visualization import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_training_history,
)


def _ensure_distraction_splits(max_samples: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    proc_dir = PROCESSED_DATA_DIR / "distraction"
    if not (proc_dir / "train.csv").exists():
        summary = prepare_state_farm_dataset(deduplicate=True)
    else:
        with (proc_dir / "preprocessing_metadata.json").open("r", encoding="utf-8") as fh:
            summary = json.load(fh)

    train_df = pd.read_csv(proc_dir / "train.csv")
    val_df = pd.read_csv(proc_dir / "val.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")

    if max_samples is not None and max_samples > 0:
        n_cls = len(STATE_FARM_CLASS_CODES)
        train_df = train_df.groupby("label_idx", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max(1, int(max_samples * 0.7 // n_cls))), random_state=SEED)
        ).reset_index(drop=True)
        val_df = val_df.groupby("label_idx", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max(1, int(max_samples * 0.15 // n_cls))), random_state=SEED)
        ).reset_index(drop=True)
        test_df = test_df.groupby("label_idx", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max(1, int(max_samples * 0.15 // n_cls))), random_state=SEED)
        ).reset_index(drop=True)

    return train_df, val_df, test_df, summary


def _evaluate_saved(model_path: Path, test_ds: tf.data.Dataset, y_true: np.ndarray, input_shape: tuple) -> Dict[str, Any]:
    class_labels = [STATE_FARM_CLASSES[c] for c in STATE_FARM_CLASS_CODES]
    model = tf.keras.models.load_model(model_path)
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    metrics = compute_classification_metrics(y_true, y_pred, y_prob, class_labels)
    latency = benchmark_keras_latency(model, input_shape)
    metrics.update(latency)
    return metrics


def train_distraction(epochs: int = 12, batch_size: int = 32, max_samples: int | None = None) -> Dict[str, Any]:
    tf.keras.utils.set_random_seed(SEED)
    train_df, val_df, test_df, pre_summary = _ensure_distraction_splits(max_samples=max_samples)
    class_weights = compute_balanced_class_weights(train_df["label_idx"].tolist())

    # IMPORTANT: Disable horizontal flip because left vs right hand/phone classes are asymmetric!
    train_ds = make_tf_dataset(
        train_df,
        DISTRACTION_IMG_SIZE,
        batch_size=batch_size,
        shuffle=True,
        augment=True,
        allow_horizontal_flip=False,
    )
    val_ds = make_tf_dataset(val_df, DISTRACTION_IMG_SIZE, batch_size=batch_size, shuffle=False, augment=False)
    test_ds = make_tf_dataset(test_df, DISTRACTION_IMG_SIZE, batch_size=batch_size, shuffle=False, augment=False)
    y_test = test_df["label_idx"].to_numpy()

    input_shape = (DISTRACTION_IMG_SIZE[1], DISTRACTION_IMG_SIZE[0], 3)
    num_classes = len(STATE_FARM_CLASS_CODES)
    class_labels = [STATE_FARM_CLASSES[c] for c in STATE_FARM_CLASS_CODES]
    models_dir = DISTRACTION_MODEL_PATH.parent
    cnn_ckpt = models_dir / "distraction_custom_cnn.keras"
    mob_ckpt = models_dir / "distraction_mobilenetv2.keras"

    print("\n--- Training Distraction Custom CNN ---")
    cnn = build_custom_cnn(input_shape, num_classes, name="distraction_custom_cnn")
    cnn.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    h_cnn = cnn.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=make_callbacks(cnn_ckpt, patience_stop=4),
        verbose=1,
    )
    cnn_history = {k: [float(v) for v in vals] for k, vals in h_cnn.history.items()}
    plot_training_history(cnn_history, "Distraction Custom CNN", GRAPHS_DIR / "distraction_custom_cnn_history.png")
    cnn_metrics = _evaluate_saved(cnn_ckpt, test_ds, y_test, input_shape)
    plot_confusion_matrix(
        cnn_metrics["confusion_matrix"],
        class_labels,
        "Distraction Custom CNN Confusion Matrix",
        CONFUSION_MATRICES_DIR / "distraction_custom_cnn_cm.png",
    )

    print("\n--- Training Distraction MobileNetV2 (Feature Extraction + Fine-Tuning) ---")
    mob_model, mob_base = build_mobilenetv2(input_shape, num_classes, name="distraction_mobilenetv2")
    stage1_epochs = max(3, epochs // 2)
    stage2_epochs = max(3, epochs - stage1_epochs)

    mob_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    h_mob1 = mob_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        class_weight=class_weights,
        callbacks=make_callbacks(mob_ckpt, patience_stop=3),
        verbose=1,
    )

    mob_base.trainable = True
    for layer in mob_base.layers[:-35]:
        layer.trainable = False
    mob_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    h_mob2 = mob_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage2_epochs,
        class_weight=class_weights,
        callbacks=make_callbacks(mob_ckpt, patience_stop=4),
        verbose=1,
    )
    mob_history = merge_histories(h_mob1.history, h_mob2.history)
    plot_training_history(mob_history, "Distraction MobileNetV2", GRAPHS_DIR / "distraction_mobilenetv2_history.png")
    mob_metrics = _evaluate_saved(mob_ckpt, test_ds, y_test, input_shape)
    plot_confusion_matrix(
        mob_metrics["confusion_matrix"],
        class_labels,
        "Distraction MobileNetV2 Confusion Matrix",
        CONFUSION_MATRICES_DIR / "distraction_mobilenetv2_cm.png",
    )

    candidates = [
        ("Custom CNN", cnn_ckpt, cnn_metrics, cnn_history),
        ("MobileNetV2", mob_ckpt, mob_metrics, mob_history),
    ]
    best_name, best_path, best_metrics, _ = max(
        candidates, key=lambda x: (x[2]["f1_macro"], x[2]["accuracy"])
    )
    best_model = tf.keras.models.load_model(best_path)
    best_model.save(DISTRACTION_MODEL_PATH)

    comparison_rows = [
        {"model_name": "Custom CNN", **cnn_metrics},
        {"model_name": "MobileNetV2", **mob_metrics},
    ]
    plot_model_comparison(
        comparison_rows,
        "Distraction Classification: Custom CNN vs MobileNetV2",
        GRAPHS_DIR / "distraction_model_comparison.png",
    )

    metadata = load_model_metadata(MODEL_METADATA_PATH)
    metadata["distraction"] = {
        "status": "Trained",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": pre_summary.get("dataset", "State Farm Distracted Driver Detection"),
        "reduced_data_mode": bool(max_samples is not None),
        "split_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "subject_independent": pre_summary.get("subject_independent", True),
        "class_codes": list(STATE_FARM_CLASS_CODES),
        "class_names": class_labels,
        "input_size": list(DISTRACTION_IMG_SIZE),
        "best_architecture": best_name,
        "model_path": str(DISTRACTION_MODEL_PATH),
        "test_metrics": best_metrics,
        "experiments": {
            "Custom CNN": {"metrics": cnn_metrics, "history": cnn_history},
            "MobileNetV2": {"metrics": mob_metrics, "history": mob_history},
        },
    }
    save_model_metadata(MODEL_METADATA_PATH, metadata)
    print(f"\n[DONE] Best Distraction Model: {best_name} | Test Acc: {best_metrics['accuracy']} | F1: {best_metrics['f1_macro']}")
    return metadata["distraction"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    train_distraction(epochs=args.epochs, batch_size=args.batch_size, max_samples=args.max_samples)
