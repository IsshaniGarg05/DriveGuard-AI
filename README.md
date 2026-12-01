# DriveGuard AI

# 🚗 DriveGuard AI

## 🌐 Live Demo
[🚀 CLICK HERE TO OPEN DRIVEGUARD AI](https://driveguard-ai1.streamlit.app)

DriveGuard AI is an academic, local-only driver drowsiness and distraction monitoring prototype. It combines MediaPipe FaceLandmarker geometry, eye-state and yawning Keras models, temporal persistence, a calibrated risk engine, audio/TTS alerts, a Streamlit dashboard, video upload, session reports, and Grad-CAM.

> **Safety notice:** This system is not a certified automotive or medical device and must not replace attentive driving or professional safety systems.

## Quick Start

DriveGuard AI is an academic, local-only driver drowsiness and distraction monitoring prototype. It combines MediaPipe FaceLandmarker geometry, eye-state and yawning Keras models, temporal persistence, a calibrated risk engine, audio/TTS alerts, a Streamlit dashboard, video upload, session reports, and Grad-CAM.

> **Safety notice:** This system is not a certified automotive or medical device and must not replace attentive driving or professional safety systems.

## Quick Start

```powershell
cd d:\ML\DriveGuard-AI
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`.

## Main Features

- Live webcam and uploaded-video processing
- 478-point MediaPipe FaceLandmarker
- Eye-state CNN and EAR fusion
- Yawning CNN plus MAR fallback
- Head pose, head nod, gaze direction, blink, PERCLOS and temporal smoothing
- Ten-class State Farm distraction architecture (inactive until the competition dataset/model is supplied)
- Interpretable LOW/MEDIUM/HIGH/CRITICAL risk scoring
- Cooldown-controlled tones and optional voice warnings
- Seven-page Streamlit dashboard
- CSV, JSON, PDF and annotated-video exports
- Actual Grad-CAM for compatible saved Keras models

## Verified Runtime

- Python 3.13.5
- TensorFlow 2.22.0 CPU
- OpenCV 5.1.0
- MediaPipe 1.2.3
- Streamlit 1.67.0
- Native Windows CPU inference; native TensorFlow 2.22 does not expose GPU support on Windows
- Webcam indices 0 and 1 were detected; index 0 opened successfully during inspection
- MediaPipe `face_landmarker.task` initialized successfully
- Existing unit suite passes: `7` tests

## Actual Saved Models

| Task | Selected model | Test result |
|---|---|---|
| Eye state | `models/eye_state_model.keras` | Accuracy 91.61%, macro F1 81.79%, 572 test samples |
| Yawning | `models/yawning_model.keras` | Accuracy 84.54%, macro F1 84.41%, 207 test samples |
| Distraction | Not present | Requires State Farm authenticated data and training |

Custom CNN and MobileNetV2 variants are preserved separately in `models/`.

## Datasets

- Eye-state: 4,000 local valid images; subject-independent split.
- Yawning: 1,448 local valid images; split metadata available.
- State Farm: blocked pending Kaggle competition authentication and accepted rules.
- Drowsiness supplementary/raw folders exist where downloaded; no fabricated metrics are used.

See `docs/dataset_documentation.md`.

## Training

```powershell
python -m training.train_eye_state --epochs 10 --batch-size 32
python -m training.train_yawning --epochs 12 --batch-size 32
python -m training.train_distraction --epochs 12 --batch-size 32
python -m training.compare_models
python -m training.evaluate_models
```

Do not retrain eye/yawning models unless a genuine change is required. State Farm training should use its `driver_imgs_list.csv` subject-independent split.

## Testing

```powershell
python -m pytest -q
```

## State Farm Kaggle Setup

1. Sign in to Kaggle and accept the State Farm competition rules.
2. Download `kaggle.json` from your Kaggle account settings.
3. Place it at `%USERPROFILE%\.kaggle\kaggle.json`, or set `KAGGLE_USERNAME` and `KAGGLE_KEY`.
4. Extract `train/`, `img/` or the competition structure plus `driver_imgs_list.csv` into `data/distraction/` or `data/raw/state_farm/`.
5. Run `python -m training.train_distraction`.

No passwords or API credentials are requested or stored by the application.

## Demonstration

1. Open the Home page and verify component status.
2. Open Live Driver Monitoring and choose Live Webcam.
3. Position the laptop so the face and upper torso/steering area are visible.
4. Allow Windows camera access for VS Code/Python/localhost.
5. Start monitoring and demonstrate closed-eye, yawn, pose/gaze and video upload behavior.
6. Open Session Report and generate PDF/CSV exports.

## Limitations

- Laptop webcams cannot reproduce fixed in-car fields of view or vehicle-safe mounting.
- State Farm predictions require real upper-body context and are unavailable until trained.
- Offline yawning training and MediaPipe/MAR fallback are not identical evidence sources.
- Live thresholds may need calibration for lighting and face/camera distance.
- Native Windows TensorFlow is CPU-only in this environment.

See `DEVELOPMENT_STATUS.md` for the audited implementation status and remaining external requirements.
