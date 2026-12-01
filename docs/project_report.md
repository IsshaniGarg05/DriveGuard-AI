# DriveGuard AI – University Project Report

## Abstract
DriveGuard AI is a local Python/CV prototype for detecting drowsiness and driver distraction. The implemented system combines MediaPipe facial landmarks, EAR/MAR geometry, head-pose/gaze features, eye-state and yawning CNN inference, temporal smoothing, risk scoring, session analytics, alerts, and a Streamlit dashboard. The eye-state and yawning models are real saved experiments. State Farm distraction remains externally blocked until authenticated Kaggle competition data and a trained model are available.

## Problem Statement
Unsafe driving can result from prolonged eye closure, fatigue, repeated yawning, head nodding, sustained gaze away from the road, phone use, and other distracted behaviours. A useful prototype must combine appearance, geometry, temporal persistence, and interpretable risk rather than issuing alerts from isolated noisy frames.

## Objectives
1. Provide local real-time face and gaze/pose monitoring.
2. Detect open/closed eye states and yawning cues.
3. Support ten-class upper-body distraction classification when State Farm data is available.
4. Prevent transient predictions from creating repeated false alarms.
5. Provide session summaries and privacy-preserving local reports.

## Methodology
- **Dataset processing:** recursive image validation, duplicate detection, reproducible splitting, preprocessing metadata and class labels.
- **Eye/yawn models:** Custom CNN and MobileNetV2 comparisons, held-out test evaluation, checkpointing, early stopping and learning-rate reduction.
- **Geometry:** EAR, MAR, solvePnP pitch/yaw/roll and refined iris gaze.
- **Temporal analysis:** deques for rolling PERCLOS, blink duration and yawning frequency; EMA smoothing and hysteresis.
- **Risk:** evidence-weighted 0–100 score with LOW/MEDIUM/HIGH/CRITICAL thresholds.
- **Deployment:** once-only model loading, frame strides, local webcam/MP4 capture and Streamlit UI.

## Verified Results

| Task | Best architecture | Test accuracy | Macro F1 | ROC-AUC | Test samples |
|---|---|---:|---:|---:|---:|
| Eye state | MobileNetV2 | 91.61% | 0.8179 | 0.8474 | 572 |
| Yawning | MobileNetV2 | 84.54% | 0.8441 | 0.9166 | 207 |

The eye-state Custom CNN validation history reached 99.79% in epoch 5 onward; this is retained as validation-history evidence and is not reported as held-out test accuracy. Distraction and DDD claims remain without fabricated metrics.

## Architecture and Modules

`camera.py` abstracts webcam/video capture. `landmark_extractor.py` initializes the MediaPipe Task. `feature_engineering.py` calculates EAR/MAR/pose/gaze. `drowsiness_detector.py` and `distraction_detector.py` wrap saved CNN inference. `temporal_analyzer.py` maintains windows and persistence. `risk_engine.py` generates calibrated levels. `alert_manager.py` controls tones/TTS cooldown. `session_manager.py` stores timeline/alert logs. Streamlit pages provide operations and reporting.

## Limitations

- The distraction model is not currently trained/saved.
- Webcam lighting, angle and upper-torso visibility affect all CV estimates.
- A laptop webcam is not an in-car camera and should not be used for safety-critical decisions.
- Native Windows TensorFlow is CPU-only in this environment.
- Facial landmark and CNN confidence do not establish medical drowsiness.

## Conclusion
The core local pipeline, training artifacts, dashboard, temporal logic, unit tests and report tools are integrated. The remaining primary external task is the authenticated State Farm dataset and trained distraction model. After that, the existing training script can generate genuine metrics without recreating the project.

## Viva Questions and Answers

**Why not sum all model probabilities directly?**  
The risk engine assigns interpretable evidence points and applies temporal persistence, preventing unrelated probabilities and isolated frames from being falsely combined.

**Why preserve EAR when using an eye CNN?**  
EAR provides an independent geometric signal and fallback. The temporal analyzer fuses it with CNN probability using configurable weights.

**Why is full-frame used for distraction?**  
State Farm classes depend on hands and upper-body actions. Face-only cropping would remove the phone, steering wheel, drink or reaching context.

**Why isn't State Farm treated as complete?**  
No authenticated local competition dataset or trained distraction model was verified. The system explicitly reports unavailable status rather than inventing predictions.

**What is PERCLOS?**  
PERCLOS is the proportion of eye-closed samples over a rolling window, used as a temporal drowsiness indicator rather than an instantaneous measurement.

**What happens if a face is not detected?**  
Temporal face-loss timers reset short closure/yawn signals, while missing-face duration can contribute to risk if sustained.

**Is this safe for real driving?**  
No. It is an academic prototype and has no automotive safety certification.
