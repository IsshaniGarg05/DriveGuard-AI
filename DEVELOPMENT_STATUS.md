# DriveGuard AI — Development Status Audit

**Audit date:** 2026-12-01  
**Workspace:** `d:\ML\DriveGuard-AI`

## Status Legend
- **VERIFIED COMPLETE** — inspected and executed successfully.
- **PARTIALLY COMPLETE** — substantial implementation exists but an external dataset/hardware/software item remains.
- **INCOMPLETE** — functionality exists only partially or is not yet implemented.
- **BROKEN** — implementation fails verification.
- **BLOCKED BY EXTERNAL REQUIREMENT** — valid implementation exists, but required external data/authentication/hardware prevents completion.

## Progress Table

| Component | Status | Evidence / next action |
|---|---|---|
| Virtual environment / dependencies | VERIFIED COMPLETE | Python 3.13.5, TensorFlow 2.22.0, OpenCV 5.1.0, MediaPipe 1.2.3, Streamlit 1.67.0. Native Windows TensorFlow GPU is unavailable; CPU verified. |
| Unit tests | VERIFIED COMPLETE | `python -m pytest -q` passes all 7 tests. |
| Eye-state dataset | VERIFIED COMPLETE | 4,000 valid images in `data/eye_state`. Processed manifests exist under `data/processed/eye_state` with subject-independent split counts 2,484 train / 944 val / 572 test. |
| Eye-state Custom CNN | VERIFIED COMPLETE | `models/eye_state_custom_cnn.keras` loads: input `(96,96,3)`, output `(2,)`. Test accuracy 90.91%, F1 0.7982. |
| Eye-state MobileNetV2 | VERIFIED COMPLETE | `models/eye_state_mobilenetv2.keras` and selected `models/eye_state_model.keras` load. Test accuracy 91.61%, F1 0.8179. |
| Yawning dataset | VERIFIED COMPLETE | 1,448 valid images in `data/yawning`, with processed train/val/test manifests. |
| Yawning Custom CNN | VERIFIED COMPLETE | `models/yawning_custom_cnn.keras` loads. Test accuracy 72.95%, F1 0.7089. |
| Yawning MobileNetV2 | VERIFIED COMPLETE | `models/yawning_mobilenetv2.keras` and selected `models/yawning_model.keras` load. Test accuracy 84.54%, F1 0.8441. |
| State Farm distraction dataset | BLOCKED BY EXTERNAL REQUIREMENT | Kaggle competition data and `driver_imgs_list.csv` are not present. `data/distraction` is empty. Kaggle authentication and competition acceptance are required. |
| Distraction model/training | BLOCKED BY EXTERNAL REQUIREMENT | Training script is implemented, but no `models/distraction_model.keras` exists. The live pipeline degrades safely to geometry and does not fabricate predictions. |
| MediaPipe FaceLandmarker | VERIFIED COMPLETE | `models/face_landmarker.task` initializes successfully and returned 478 landmarks support. |
| Camera capture | VERIFIED COMPLETE | Camera indices 0 and 1 were detected and index 0 opened successfully in DirectShow mode. |
| Eye/CNN inference pipeline | PARTIALLY COMPLETE | Model loading and prediction wrappers verified. Live pipeline test may be CPU/latency constrained; no distraction model is available. |
| Yawning inference | VERIFIED COMPLETE | Yawning CNN integration uses mouth ROI plus MAR temporal/geometric fallback. |
| Temporal/risk/alerts | VERIFIED COMPLETE | Existing unit tests verify normal blink handling, prolonged closure, persistent phone distraction, and alert cooldown/mute. |
| Live webcam dashboard | PARTIALLY COMPLETE | Streamlit dashboard serves HTTP 200 and live pipeline exists. Final sustained webcam UI loop and continuous session stop behavior require live desktop validation. |
| Video upload | PARTIALLY COMPLETE | Frame-by-frame upload mode, progress preview, session timeline, and optional annotated MP4 export are implemented. |
| Session report/CSV/PDF | VERIFIED COMPLETE | CSV, timeline JSON, alert CSV persistence and ReportLab PDF functions exist. PDF export should be rerun after new session generation. |
| Grad-CAM | PARTIALLY COMPLETE | Actual model Grad-CAM implementation exists and is integrated, but it needs UI verification with real test samples. |
| TFLite inference work | INCOMPLETE | No `.tflite` artifacts or TFLite benchmark scripts were found. |
| DDD raw dataset | PARTIALLY COMPLETE | Drowsiness raw folder structure exists, but licence/count/history claims are not treated as verified training evidence beyond local file inspection. |
| Dashboard pages | VERIFIED COMPLETE | Home, Live, Drowsiness, Distraction, Model Performance, Session Report, and Settings pages are implemented. |
| Documentation | INCOMPLETE | Architecture and dataset docs exist; README and project report are missing and are being added. |

## Previously Completed and Preserved

- Eye-state preprocessing, subject-independent splitting, Custom CNN and MobileNetV2 experiments.
- Yawning preprocessing and Custom CNN/MobileNetV2 experiments.
- Saved eye-state and yawning Keras models plus both architecture variants.
- MediaPipe 478-landmark pipeline, EAR/MAR/head pose/gaze geometry.
- Temporal analyzer, risk engine, alert manager, session manager.
- Streamlit seven-page dashboard and PDF/CSV utilities.
- Unit test suite.

## Verified Saved Models

| Model | File | Input | Output | Load result |
|---|---|---:|---:|---|
| Eye Custom CNN | `models/eye_state_custom_cnn.keras` | 96×96×3 | 2 classes | Loads successfully |
| Eye MobileNetV2 | `models/eye_state_mobilenetv2.keras` | 96×96×3 | 2 classes | Loads successfully |
| Selected eye model | `models/eye_state_model.keras` | 96×96×3 | 2 classes | Loads successfully |
| Yawn Custom CNN | `models/yawning_custom_cnn.keras` | 128×128×3 | 2 classes | Loads successfully |
| Yawn MobileNetV2 | `models/yawning_mobilenetv2.keras` | 128×128×3 | 2 classes | Loads successfully |
| Selected yawn model | `models/yawning_model.keras` | 128×128×3 | 2 classes | Loads successfully |
| Face landmarker | `models/face_landmarker.task` | MediaPipe Task | 478 landmarks | Initializes successfully |

No saved distraction model was found.

## Dataset and Experimental Evidence

- Eye-state test metrics: accuracy 91.61%, macro precision 95.38%, macro recall 76.00%, macro F1 81.79%, ROC-AUC 84.74%, 572 test samples.
- Eye-state Custom CNN test accuracy 90.91% and F1 79.82%; MobileNetV2 is the saved best architecture.
- Yawning test metrics: accuracy 84.54%, macro precision 85.86%, macro recall 84.59%, macro F1 84.41%, ROC-AUC 91.66%, 207 test samples.
- The earlier 99.79% history entry is preserved as the Custom CNN validation-history value, not misrepresented as the held-out test accuracy.
- State Farm: not available locally; no distraction metrics are fabricated.
- TFLite: no benchmark artifacts found.

## Broken Components

- No definitively broken core unit test or model-load failure was found.
- Live UI continuity and real desktop camera permission behavior require manual verification in Streamlit/browser mode.

## Next Implementation Tasks

1. Complete final README and academic report documentation.
2. Validate the Streamlit live session loop and stopping behavior on a desktop browser.
3. Re-run Grad-CAM through the UI on held-out eye/yawning images.
4. Add camera/Streamlit runtime diagnostics where needed.
5. Obtain Kaggle-authenticated State Farm data, run the existing subject-independent training pipeline, and evaluate without modifying the eye/yawn models.
6. If TFLite benchmarking is required, add a reproducible conversion/benchmark script and save only genuinely measured artifacts.

## External Requirements

- **State Farm data:** Kaggle account, accepted competition rules, `kaggle.json` or environment credentials.
- **Live demo:** camera permission and an upper-body, laptop-safe camera position.
- **No credentials or passwords are stored in this repository.**
