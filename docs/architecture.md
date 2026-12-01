# DriveGuard AI – System Architecture

## 1. High-Level Pipeline
DriveGuard AI follows a modular, layered computer vision and deep learning pipeline that separates **offline model training** from **real-time inference**:

```
Video Source (Webcam / MP4)
   │
   ▼
src/camera.py (VideoStream)
   │
   ├──► src/landmark_extractor.py (MediaPipe FaceLandmarker: 478 landmarks)
   │         │
   │         ▼
   │    src/feature_engineering.py
   │      • Eye Aspect Ratio (EAR)
   │      • Mouth Aspect Ratio (MAR)
   │      • 3D Head Pose (cv2.solvePnP: Pitch, Yaw, Roll)
   │      • Iris Gaze Offset (Left/Right/Up/Down/Center)
   │      • Eye & Mouth ROI Crops
   │
   ├──► src/drowsiness_detector.py
   │      • Eye-State CNN (models/eye_state_model.keras) on Eye ROIs
   │      • Yawning CNN (models/yawning_model.keras) on Driver Frame (or MAR fallback)
   │
   └──► src/distraction_detector.py
          • Upper-Body 10-Class CNN (models/distraction_model.keras) on Full Frame
   │
   ▼
src/temporal_analyzer.py
   • EMA Probability Smoothing & Confidence Filtering
   • Normal Blink Filtering (<= 0.40s) vs Long Blinks (>= 0.50s) vs Prolonged Closure (>= 1.50s)
   • Rolling PERCLOS over configurable window (30s)
   • Yawn Duration & Frequency, Head Nod Persistence, Looking-Away Persistence
   │
   ▼
src/risk_engine.py
   • Interpretable Calibrated Scoring (0–100) + Multi-Indicator Escalation
   • Levels: LOW (0–25), MEDIUM (26–55), HIGH (56–80), CRITICAL (81–100)
   │
   ├──► src/alert_manager.py (Non-blocking Audio Tones + TTS Voice + Cooldown + Mute)
   ├──► src/session_manager.py (Telemetry Buffering + CSV/JSON Session Logs)
   └──► dashboard/* & utils/report_generator.py (Streamlit UI, Grad-CAM, PDF Reports)
```

## 2. Key Architectural Decisions
1. **No Face-Only Cropping for Distraction:** State Farm classes (`c1–c9`) capture steering wheel, phone hand placement, drinking, and reaching behind. `DistractionDetector` always receives the full upper-body camera frame resized to `224x224`.
2. **Separation of Appearance vs. Geometry for Gaze/Pose:** Head orientation and iris gaze are computed by `cv2.solvePnP` and MediaPipe's refined iris landmarks rather than falsely claiming "looking away" is a supervised State Farm CNN class.
3. **Temporal Hysteresis & Blink Filtering:** Isolated single-frame predictions never trigger alerts. Short blinks (`<= 0.40s`) increment blink rate without triggering drowsiness. Prolonged closures (`>= 1.50s`), repeated long blinks, sustained yawns, or high PERCLOS escalate risk cleanly.
4. **CPU Optimization for Standard Laptops:** Models are loaded once via `@st.cache_resource`, inference uses configurable frame strides (`distraction_frame_stride`, `eye_frame_stride`, `yawn_frame_stride`), and audio runs on a dedicated background worker queue so TTS never blocks frame capture.
5. **Graceful Degradation:** Missing model weights or unavailable webcams never crash the dashboard; geometric EAR/MAR fallbacks and Video Upload Mode keep the system operational and transparent.
