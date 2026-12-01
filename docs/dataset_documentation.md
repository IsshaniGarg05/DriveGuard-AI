# DriveGuard AI – Dataset Documentation

## 1. Dataset Inventory & Sources

### Dataset A: State Farm Distracted Driver Detection (10-Class Distraction)
- **Source:** [Kaggle State Farm Competition](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data)
- **Expected Scale:** ~22,424 labelled training images across 10 classes (`c0`–`c9`), plus `driver_imgs_list.csv` subject metadata.
- **Classes:**
  - `c0`: Safe driving
  - `c1`: Texting – right
  - `c2`: Talking on the phone – right
  - `c3`: Texting – left
  - `c4`: Talking on the phone – left
  - `c5`: Operating the radio
  - `c6`: Drinking
  - `c7`: Reaching behind
  - `c8`: Hair and makeup
  - `c9`: Talking to passenger
- **Access & Terms:** Requires accepting Kaggle competition rules and authenticating via `~/.kaggle/kaggle.json` (or `KAGGLE_USERNAME` / `KAGGLE_KEY`). The competition's unlabelled `imgs/test/` folder is never used as labelled training data.
- **Subject-Independent Splitting:** `training/dataset_manager.py` groups strictly by `subject` from `driver_imgs_list.csv` using `StratifiedGroupKFold` (70/15/15 train/val/test) and asserts zero driver overlap across splits.
- **Augmentation Rule:** Horizontal flipping is **explicitly disabled** for State Farm because left-hand (`c3`, `c4`) and right-hand (`c1`, `c2`) activities are semantically distinct classes.

### Dataset B: Open and Closed Eye Dataset (4,000 Images)
- **Source:** Kaggle public dataset `dhirdevansh/eye-dataset-openclose-for-drowsiness-prediction` (sourced from MRL Eye Dataset)
- **Verified Counts:** 2,000 `Closed_Eyes` + 2,000 `Open_Eyes` = **4,000 valid images** (0 corrupted, 0 exact MD5 duplicates).
- **Subject Metadata:** Filenames encode MRL subject IDs (e.g., `s0001_00001_...png`). `dataset_manager.py` parses subject IDs and performs a **subject-independent 70/15/15 split** (Train: 2,484 | Val: 944 | Test: 572).
- **Licence / Usage:** Academic / research use on Kaggle; subject-independent splits prevent eye-identity memorization.

### Dataset C: Driver Drowsiness Dataset (DDD)
- **Source:** Kaggle public dataset `ismailnasri20/driver-drowsiness-dataset-ddd`
- **Verified Counts:** 41,793 RGB face images (`Drowsy`: 22,348 | `Non Drowsy`: 19,445), downloaded and inspected in KaggleHub cache as supplementary real-world drowsiness evaluation/reference data.

### Dataset D: Yawning Detection Dataset
- **Source:** Kaggle public dataset `serenaraju/yawn-eye-dataset-new` / `dheerajperumandla/drowsiness-dataset`
- **Verified Counts:** 723 `yawn` + 725 `no_yawn` = **1,448 valid RGB images** (`480x640`), 0 corrupted, 0 exact MD5 duplicates.
- **Split:** Stratified 70/15/15 split (Train: 1,034 | Val: 207 | Test: 207). Subject IDs are not provided in image filenames (`subject_independent: false`), which is documented transparently.

## 2. Preprocessing & Reproducibility Pipeline
Implemented in `training/dataset_manager.py`:
1. Recursive folder and CSV inspection.
2. Dual image validation (`PIL.Image.verify()` + `cv2.imread()`).
3. Exact duplicate detection and removal via MD5 file digests.
4. Automated EDA generation (`outputs/graphs/*_class_distribution.png` and `*_samples.png`).
5. Balanced class weight computation (`sklearn.utils.class_weight.compute_class_weight`).
6. Reproducible `train.csv`, `val.csv`, `test.csv`, and `preprocessing_metadata.json` saved under `data/processed/<task>/`.
