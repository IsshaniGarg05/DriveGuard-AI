"""Dataset downloader and availability checker for DriveGuard AI."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Dict, Optional

from config import DISTRACTION_DATA_DIR, EYE_STATE_DATA_DIR, RAW_DATA_DIR, YAWNING_DATA_DIR


def _copy_or_link_dataset(src_dir: Path, dst_dir: Path) -> Path:
    """Copy downloaded dataset files into workspace data/ directory cleanly."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    # Check if already populated
    if any(dst_dir.iterdir()):
        return dst_dir
    for item in src_dir.iterdir():
        target = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    return dst_dir


def download_public_kaggle_dataset(slug: str, target_dir: Path) -> Dict[str, str]:
    """Attempt downloading a public Kaggle dataset via kagglehub without bypassing auth."""
    try:
        import kagglehub
    except ImportError as exc:
        return {"status": "error", "message": f"kagglehub not installed: {exc}"}

    try:
        downloaded_path = Path(kagglehub.dataset_download(slug))
        _copy_or_link_dataset(downloaded_path, target_dir)
        return {
            "status": "downloaded",
            "slug": slug,
            "cache_path": str(downloaded_path),
            "target_dir": str(target_dir),
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "slug": slug,
            "message": str(exc),
        }


def download_state_farm_if_authenticated() -> Dict[str, str]:
    """Attempt downloading State Farm competition data ONLY if user has valid Kaggle credentials."""
    # Check if already present locally
    if list(DISTRACTION_DATA_DIR.rglob("driver_imgs_list.csv")) or list(
        (RAW_DATA_DIR / "state_farm").rglob("driver_imgs_list.csv")
    ):
        return {
            "status": "available_local",
            "message": f"State Farm dataset found locally under {DISTRACTION_DATA_DIR}.",
        }

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if not kaggle_json.exists() and not has_env:
        return {
            "status": "manual_required",
            "message": (
                "Kaggle competition authentication is required for State Farm Distracted Driver Detection "
                "(https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data). "
                "Accept the competition rules on Kaggle, place your kaggle.json in "
                f"{kaggle_json}, or extract the archive into {DISTRACTION_DATA_DIR}."
            ),
        }

    try:
        import kagglehub

        downloaded_path = Path(
            kagglehub.competition_download("state-farm-distracted-driver-detection")
        )
        _copy_or_link_dataset(downloaded_path, DISTRACTION_DATA_DIR)
        return {
            "status": "downloaded",
            "target_dir": str(DISTRACTION_DATA_DIR),
        }
    except Exception as exc:
        return {
            "status": "manual_required",
            "message": (
                f"Could not download State Farm competition data automatically: {exc}. "
                f"Please accept competition rules on Kaggle and extract files to {DISTRACTION_DATA_DIR}."
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download available real Kaggle datasets for DriveGuard AI.")
    parser.add_argument(
        "--include-ddd",
        action="store_true",
        help="Also download Driver Drowsiness Dataset (DDD, ~41.7k images) into data/raw/ddd.",
    )
    args = parser.parse_args()

    print("=== Checking Dataset A: State Farm Distracted Driver Detection ===")
    sf_res = download_state_farm_if_authenticated()
    print(sf_res)

    print("\n=== Downloading Dataset B/D Candidate: yawn-eye-dataset-new ===")
    ye_res = download_public_kaggle_dataset(
        "serenaraju/yawn-eye-dataset-new",
        RAW_DATA_DIR / "yawn_eye_dataset_new",
    )
    print(ye_res)

    print("\n=== Downloading Dataset B Candidate: dheerajperumandla/drowsiness-dataset ===")
    dr_res = download_public_kaggle_dataset(
        "dheerajperumandla/drowsiness-dataset",
        RAW_DATA_DIR / "drowsiness_dataset",
    )
    print(dr_res)

    print("\n=== Downloading Dataset B: dhirdevansh/eye-dataset-openclose-for-drowsiness-prediction (4,000 images) ===")
    mrl_res = download_public_kaggle_dataset(
        "dhirdevansh/eye-dataset-openclose-for-drowsiness-prediction",
        EYE_STATE_DATA_DIR,
    )
    print(mrl_res)

    if args.include_ddd:
        print("\n=== Downloading Dataset C: ismailnasri20/driver-drowsiness-dataset-ddd ===")
        ddd_res = download_public_kaggle_dataset(
            "ismailnasri20/driver-drowsiness-dataset-ddd",
            RAW_DATA_DIR / "ddd",
        )
        print(ddd_res)

    # Populate data/yawning from yawn-eye-dataset-new if available
    yawn_src = RAW_DATA_DIR / "yawn_eye_dataset_new"
    if yawn_src.exists() and not any(YAWNING_DATA_DIR.iterdir()):
        for folder in yawn_src.rglob("*"):
            if folder.is_dir() and folder.name.lower() in {"yawn", "no_yawn"}:
                shutil.copytree(folder, YAWNING_DATA_DIR / folder.name, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
