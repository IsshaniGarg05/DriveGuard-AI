"""Re-evaluate saved .keras models on their held-out test sets and refresh metrics."""

from __future__ import annotations

import pandas as pd
import numpy as np
import tensorflow as tf

from config import (
    DISTRACTION_IMG_SIZE,
    DISTRACTION_MODEL_PATH,
    EYE_IMG_SIZE,
    EYE_STATE_CLASSES,
    EYE_STATE_MODEL_PATH,
    MODEL_METADATA_PATH,
    PROCESSED_DATA_DIR,
    STATE_FARM_CLASSES,
    STATE_FARM_CLASS_CODES,
    YAWNING_CLASSES,
    YAWNING_IMG_SIZE,
    YAWNING_MODEL_PATH,
)
from training.model_builders import make_tf_dataset
from utils.metrics import (
    benchmark_keras_latency,
    compute_classification_metrics,
    load_model_metadata,
    save_model_metadata,
)


def evaluate_saved_models() -> dict:
    metadata = load_model_metadata(MODEL_METADATA_PATH)
    tasks = [
        (
            "distraction",
            DISTRACTION_MODEL_PATH,
            PROCESSED_DATA_DIR / "distraction" / "test.csv",
            DISTRACTION_IMG_SIZE,
            [STATE_FARM_CLASSES[c] for c in STATE_FARM_CLASS_CODES],
        ),
        (
            "eye_state",
            EYE_STATE_MODEL_PATH,
            PROCESSED_DATA_DIR / "eye_state" / "test.csv",
            EYE_IMG_SIZE,
            list(EYE_STATE_CLASSES),
        ),
        (
            "yawning",
            YAWNING_MODEL_PATH,
            PROCESSED_DATA_DIR / "yawning" / "test.csv",
            YAWNING_IMG_SIZE,
            list(YAWNING_CLASSES),
        ),
    ]

    results = {}
    for task_key, model_path, test_csv, img_size, class_names in tasks:
        if not model_path.exists() or not test_csv.exists():
            print(f"[SKIP] {task_key}: model_exists={model_path.exists()}, test_csv_exists={test_csv.exists()}")
            continue
        test_df = pd.read_csv(test_csv)
        test_ds = make_tf_dataset(test_df, img_size, batch_size=32, shuffle=False, augment=False)
        model = tf.keras.models.load_model(model_path)
        y_prob = model.predict(test_ds, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)
        y_true = test_df["label_idx"].to_numpy()
        metrics = compute_classification_metrics(y_true, y_pred, y_prob, class_names)
        metrics.update(benchmark_keras_latency(model, (img_size[1], img_size[0], 3)))
        results[task_key] = metrics

        if task_key in metadata:
            metadata[task_key]["test_metrics"] = metrics
        print(f"[EVAL] {task_key}: Acc={metrics['accuracy']} F1={metrics['f1_macro']} FPS={metrics['estimated_fps']}")

    save_model_metadata(MODEL_METADATA_PATH, metadata)
    return results


if __name__ == "__main__":
    evaluate_saved_models()
