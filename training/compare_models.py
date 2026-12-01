"""Generate cross-model comparison tables and charts from saved experiment metadata."""

from __future__ import annotations

import pandas as pd

from config import GRAPHS_DIR, MODEL_METADATA_PATH, OUTPUTS_DIR
from utils.metrics import load_model_metadata
from utils.visualization import plot_model_comparison


def compare_all_models() -> pd.DataFrame:
    metadata = load_model_metadata(MODEL_METADATA_PATH)
    rows = []
    for task_key in ("distraction", "eye_state", "yawning"):
        task_info = metadata.get(task_key, {})
        experiments = task_info.get("experiments", {})
        for arch_name, exp_data in experiments.items():
            m = exp_data.get("metrics", {})
            rows.append(
                {
                    "task": task_key,
                    "model_name": f"{task_key}:{arch_name}",
                    "architecture": arch_name,
                    "accuracy": m.get("accuracy"),
                    "precision_macro": m.get("precision_macro"),
                    "recall_macro": m.get("recall_macro"),
                    "f1_macro": m.get("f1_macro"),
                    "roc_auc": m.get("roc_auc"),
                    "mean_latency_ms": m.get("mean_latency_ms"),
                    "estimated_fps": m.get("estimated_fps"),
                    "is_best": task_info.get("best_architecture") == arch_name,
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        out_csv = OUTPUTS_DIR / "model_comparison_summary.csv"
        df.to_csv(out_csv, index=False)
        plot_model_comparison(
            df.to_dict(orient="records"),
            "DriveGuard AI - Model Performance Comparison",
            GRAPHS_DIR / "overall_model_comparison.png",
        )
        print(df.to_string(index=False))
    else:
        print("No trained model experiments found in model_metadata.json.")
    return df


if __name__ == "__main__":
    compare_all_models()
