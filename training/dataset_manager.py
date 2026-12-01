"""Dataset inspection, validation, deduplication, EDA, and subject-independent splitting."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

from config import (
    DISTRACTION_DATA_DIR,
    EYE_STATE_DATA_DIR,
    GRAPHS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SEED,
    STATE_FARM_CLASSES,
    YAWNING_DATA_DIR,
)
from utils.visualization import plot_class_distribution, plot_sample_grid

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_image(path: Path) -> bool:
    """Verify image integrity via PIL header check and OpenCV decode."""
    if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        arr = cv2.imread(str(path))
        if arr is None or arr.size == 0 or arr.shape[0] < 4 or arr.shape[1] < 4:
            return False
        return True
    except Exception:
        return False


def compute_balanced_class_weights(labels: List[int]) -> Dict[int, float]:
    """Compute balanced class weights to counter dataset imbalance."""
    unique_classes = np.unique(labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=np.asarray(labels),
    )
    return {int(cls): round(float(w), 4) for cls, w in zip(unique_classes, weights)}


def _group_split_70_15_15(
    df: pd.DataFrame,
    label_col: str = "label_idx",
    group_col: str = "subject_id",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Subject-independent 70/15/15 split using StratifiedGroupKFold when groups allow."""
    unique_groups = df[group_col].nunique()
    if unique_groups >= 7:
        # 5-fold puts ~20% in val+test? Better: 10-fold -> 7 folds train, 1.5~2 val, 1.5~1 test;
        # Using 6 folds (approx 16.7% each): 4 folds train (66.7%), 1 val (16.7%), 1 test (16.7%)
        # Or 7 folds (14.3% each): 5 train (71.4%), 1 val (14.3%), 1 test (14.3%) -> closest to 70/15/15!
        n_splits = 7 if unique_groups >= 7 else min(5, unique_groups)
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        folds = list(sgkf.split(df, df[label_col], df[group_col]))
        val_idx = folds[0][1]
        test_idx = folds[1][1]
        val_set = set(val_idx.tolist())
        test_set = set(test_idx.tolist())
        train_idx = [i for i in range(len(df)) if i not in val_set and i not in test_set]
        return (
            df.iloc[train_idx].reset_index(drop=True),
            df.iloc[val_idx].reset_index(drop=True),
            df.iloc[test_idx].reset_index(drop=True),
        )

    # Fallback: stratified random 70/15/15 when subject metadata is absent
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df[label_col],
        random_state=SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df[label_col],
        random_state=SEED,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def validate_and_deduplicate_records(
    records: List[Dict[str, Any]],
    deduplicate: bool = True,
    max_corrupt_check: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Validate image readability and optionally drop exact MD5 duplicates."""
    seen_hashes: set[str] = set()
    clean: List[Dict[str, Any]] = []
    stats = {"total_scanned": len(records), "corrupted": 0, "duplicates_removed": 0, "valid": 0}

    for i, rec in enumerate(records):
        p = Path(rec["filepath"])
        if max_corrupt_check is None or i < max_corrupt_check:
            if not is_valid_image(p):
                stats["corrupted"] += 1
                continue
        elif not p.is_file():
            stats["corrupted"] += 1
            continue

        if deduplicate:
            digest = file_md5(p)
            if digest in seen_hashes:
                stats["duplicates_removed"] += 1
                continue
            seen_hashes.add(digest)

        clean.append(rec)

    stats["valid"] = len(clean)
    return clean, stats


def prepare_state_farm_dataset(
    dataset_root: Optional[Path] = None,
    deduplicate: bool = True,
) -> Dict[str, Any]:
    """Inspect, validate, deduplicate, plot EDA, and subject-split State Farm dataset."""
    candidates = [
        dataset_root,
        DISTRACTION_DATA_DIR,
        RAW_DATA_DIR / "state_farm",
        RAW_DATA_DIR / "state-farm-distracted-driver-detection",
    ]
    root = next((p for p in candidates if p is not None and p.exists()), None)
    if root is None:
        raise FileNotFoundError(
            "State Farm dataset directory not found. Expected driver_imgs_list.csv and imgs/train/ "
            f"under {DISTRACTION_DATA_DIR} or {RAW_DATA_DIR / 'state_farm'}."
        )

    csv_matches = list(root.rglob("driver_imgs_list.csv"))
    if not csv_matches:
        raise FileNotFoundError(
            f"driver_imgs_list.csv not found under {root}. "
            "Cannot perform subject-independent split without driver metadata."
        )
    csv_path = csv_matches[0]
    base_dir = csv_path.parent
    train_img_dirs = [p for p in [base_dir / "imgs" / "train", base_dir / "train"] if p.exists()]
    if not train_img_dirs:
        raise FileNotFoundError(f"Labelled training folder imgs/train not found under {base_dir}.")
    train_img_dir = train_img_dirs[0]

    meta_df = pd.read_csv(csv_path)
    class_codes = sorted(STATE_FARM_CLASSES.keys())
    code_to_idx = {c: i for i, c in enumerate(class_codes)}

    raw_records: List[Dict[str, Any]] = []
    for _, row in meta_df.iterrows():
        cls_code = str(row["classname"]).strip()
        img_name = str(row["img"]).strip()
        subject = str(row["subject"]).strip()
        if cls_code not in code_to_idx:
            continue
        img_path = train_img_dir / cls_code / img_name
        if img_path.exists():
            raw_records.append(
                {
                    "filepath": str(img_path),
                    "subject_id": subject,
                    "class_code": cls_code,
                    "class_name": STATE_FARM_CLASSES[cls_code],
                    "label_idx": code_to_idx[cls_code],
                }
            )

    clean_records, clean_stats = validate_and_deduplicate_records(raw_records, deduplicate=deduplicate)
    df = pd.DataFrame(clean_records)
    if df.empty:
        raise RuntimeError("No valid images found in State Farm training set.")

    train_df, val_df, test_df = _group_split_70_15_15(df, label_col="label_idx", group_col="subject_id")

    # Verify zero driver leakage
    train_drivers = set(train_df["subject_id"])
    val_drivers = set(val_df["subject_id"])
    test_drivers = set(test_df["subject_id"])
    assert train_drivers.isdisjoint(val_drivers), "Driver leakage between train and val!"
    assert train_drivers.isdisjoint(test_drivers), "Driver leakage between train and test!"
    assert val_drivers.isdisjoint(test_drivers), "Driver leakage between val and test!"

    out_dir = PROCESSED_DATA_DIR / "distraction"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    # EDA plots
    counts = df["class_name"].value_counts().to_dict()
    plot_class_distribution(
        counts,
        "State Farm Distracted Driver - Class Distribution",
        GRAPHS_DIR / "distraction_class_distribution.png",
    )
    samples_by_cls: Dict[str, List[Path]] = defaultdict(list)
    for code in class_codes:
        sub = df[df["class_code"] == code]["filepath"].head(3).tolist()
        samples_by_cls[STATE_FARM_CLASSES[code]] = [Path(p) for p in sub]
    plot_sample_grid(
        samples_by_cls,
        "State Farm Distraction Dataset - Sample Images per Class",
        GRAPHS_DIR / "distraction_samples.png",
    )

    class_weights = compute_balanced_class_weights(train_df["label_idx"].tolist())
    summary = {
        "dataset": "State Farm Distracted Driver Detection",
        "root": str(base_dir),
        "cleaning_stats": clean_stats,
        "subject_independent": True,
        "num_drivers_total": int(df["subject_id"].nunique()),
        "drivers_split": {
            "train": sorted(train_drivers),
            "val": sorted(val_drivers),
            "test": sorted(test_drivers),
        },
        "split_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "class_distribution": counts,
        "class_weights": class_weights,
        "class_codes": class_codes,
    }
    with (out_dir / "preprocessing_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def _infer_subject_from_filename(path: Path) -> Optional[str]:
    """Extract subject identifier from MRL Eye (s0001_...) or similar filenames."""
    m = re.match(r"^(s\d{3,5})_", path.name, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    m2 = re.match(r"^(\d+-[A-Za-z]+)", path.name)
    if m2:
        return m2.group(1).lower()
    return None


def prepare_folder_binary_dataset(
    task_name: str,
    raw_dir: Path,
    positive_keywords: Tuple[str, ...],
    negative_keywords: Tuple[str, ...],
    canonical_names: List[str],  # [negative_name, positive_name]
    deduplicate: bool = True,
) -> Dict[str, Any]:
    """Generic inspector & splitter for folder-structured binary image datasets."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {raw_dir}")

    records: List[Dict[str, Any]] = []
    # Walk directories and match leaf folder names to negative (0) or positive (1)
    for img_path in raw_dir.rglob("*"):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parent_name = img_path.parent.name.lower()
        grandparent_name = img_path.parent.parent.name.lower() if img_path.parent.parent else ""
        folder_tokens = f"{grandparent_name}/{parent_name}"

        label_idx: Optional[int] = None
        # Check negative keywords first if they contain explicit negation like no_yawn / non
        if any(k in parent_name for k in negative_keywords):
            label_idx = 0
        elif any(k in parent_name for k in positive_keywords):
            label_idx = 1
        elif any(k in folder_tokens for k in negative_keywords):
            label_idx = 0
        elif any(k in folder_tokens for k in positive_keywords):
            label_idx = 1

        if label_idx is None:
            continue

        subj = _infer_subject_from_filename(img_path) or f"anon_{len(records)}"
        records.append(
            {
                "filepath": str(img_path),
                "subject_id": subj,
                "class_name": canonical_names[label_idx],
                "label_idx": label_idx,
            }
        )

    if not records:
        raise RuntimeError(
            f"No labelled images matched {canonical_names} under {raw_dir}."
        )

    clean_records, clean_stats = validate_and_deduplicate_records(records, deduplicate=deduplicate)
    df = pd.DataFrame(clean_records)
    has_real_subjects = df["subject_id"].apply(lambda s: not str(s).startswith("anon_")).mean() > 0.8

    train_df, val_df, test_df = _group_split_70_15_15(
        df,
        label_col="label_idx",
        group_col="subject_id",
    )

    out_dir = PROCESSED_DATA_DIR / task_name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    counts = df["class_name"].value_counts().to_dict()
    plot_class_distribution(
        counts,
        f"{task_name.replace('_', ' ').title()} - Class Distribution",
        GRAPHS_DIR / f"{task_name}_class_distribution.png",
    )
    samples_by_cls = {
        name: [Path(p) for p in df[df["class_name"] == name]["filepath"].head(4).tolist()]
        for name in canonical_names
        if not df[df["class_name"] == name].empty
    }
    plot_sample_grid(
        samples_by_cls,
        f"{task_name.replace('_', ' ').title()} - Sample Images",
        GRAPHS_DIR / f"{task_name}_samples.png",
        samples_per_class=4,
    )

    summary = {
        "dataset": task_name,
        "root": str(raw_dir),
        "cleaning_stats": clean_stats,
        "subject_independent": bool(has_real_subjects),
        "split_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "class_distribution": counts,
        "class_weights": compute_balanced_class_weights(train_df["label_idx"].tolist()),
        "class_names": canonical_names,
    }
    with (out_dir / "preprocessing_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
