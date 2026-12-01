"""Geometric facial feature engineering: EAR, MAR, head pose, gaze, and ROI crops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


# MediaPipe 468/478-point Face Mesh landmark indices
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# Iris landmarks available in refined 478-landmark FaceLandmarker
LEFT_IRIS_IDX = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]

# Mouth landmarks for MAR: horizontal corners (61, 291) and 3 vertical pairs
MOUTH_OUTER_HORIZ = (61, 291)
MOUTH_VERT_PAIRS = [(13, 14), (82, 87), (312, 317)]
MOUTH_ALL_IDX = [61, 291, 13, 14, 82, 87, 312, 317, 78, 308, 0, 17]

# 6-point canonical 3D facial model (generic anthropomorphic coordinates in mm)
MODEL_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, -330.0, -65.0),     # Chin (152)
        (-225.0, 170.0, -135.0),  # Left eye outer corner (33)
        (225.0, 170.0, -135.0),   # Right eye outer corner (263)
        (-150.0, -150.0, -125.0), # Left mouth corner (61)
        (150.0, -150.0, -125.0),  # Right mouth corner (291)
    ],
    dtype=np.float64,
)
POSE_LANDMARK_IDX = [1, 152, 33, 263, 61, 291]


@dataclass
class GeometricFeatures:
    """Per-frame geometric features extracted from facial landmarks."""

    left_ear: float
    right_ear: float
    avg_ear: float
    mar: float
    head_pitch: float
    head_yaw: float
    head_roll: float
    gaze_offset_x: float
    gaze_offset_y: float
    gaze_direction: str
    left_eye_bbox: Optional[Tuple[int, int, int, int]]
    right_eye_bbox: Optional[Tuple[int, int, int, int]]
    mouth_bbox: Optional[Tuple[int, int, int, int]]


def _euclidean(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def compute_ear(eye_points: np.ndarray) -> float:
    """Compute Eye Aspect Ratio (Soukupova & Cech, 2016) from 6 eye landmarks."""
    if len(eye_points) != 6:
        return 0.0
    v1 = _euclidean(eye_points[1], eye_points[5])
    v2 = _euclidean(eye_points[2], eye_points[4])
    h = _euclidean(eye_points[0], eye_points[3])
    if h <= 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


def compute_mar(landmarks_px: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio from inner lip vertical distances over mouth width."""
    left_c = landmarks_px[MOUTH_OUTER_HORIZ[0]]
    right_c = landmarks_px[MOUTH_OUTER_HORIZ[1]]
    horiz = _euclidean(left_c, right_c)
    if horiz <= 1e-6:
        return 0.0
    vert_sum = sum(_euclidean(landmarks_px[a], landmarks_px[b]) for a, b in MOUTH_VERT_PAIRS)
    return float(vert_sum / (len(MOUTH_VERT_PAIRS) * horiz))


def estimate_head_pose(
    landmarks_px: np.ndarray,
    frame_shape: Tuple[int, int, int],
) -> Tuple[float, float, float]:
    """Estimate head pitch, yaw, roll (degrees) via PnP solver."""
    h, w = frame_shape[:2]
    image_points = np.array(
        [landmarks_px[idx, :2] for idx in POSE_LANDMARK_IDX], dtype=np.float64
    )

    focal_length = float(w)
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rot_vec, _ = cv2.solvePnP(
        MODEL_3D_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0, 0.0

    rot_mat, _ = cv2.Rodrigues(rot_vec)
    proj_mat = np.hstack([rot_mat, np.zeros((3, 1))])
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_mat)
    pitch = float(euler_angles[0, 0])
    yaw = float(euler_angles[1, 0])
    roll = float(euler_angles[2, 0])

    # Normalize angles to [-180, 180] and adjust pitch sign convention
    def _wrap(angle: float) -> float:
        return ((angle + 180.0) % 360.0) - 180.0

    pitch = _wrap(pitch)
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180

    yaw = _wrap(yaw)
    roll = _wrap(roll)
    return round(pitch, 2), round(yaw, 2), round(roll, 2)


def estimate_gaze_offset(landmarks_px: np.ndarray) -> Tuple[float, float, str]:
    """Estimate normalized horizontal/vertical iris displacement relative to eye box."""
    if landmarks_px.shape[0] < 478:
        return 0.0, 0.0, "CENTER"

    offsets_x = []
    offsets_y = []
    for eye_idx, iris_idx in ((LEFT_EYE_IDX, LEFT_IRIS_IDX), (RIGHT_EYE_IDX, RIGHT_IRIS_IDX)):
        eye_pts = landmarks_px[eye_idx, :2]
        iris_center = landmarks_px[iris_idx[0], :2]
        min_xy = eye_pts.min(axis=0)
        max_xy = eye_pts.max(axis=0)
        box_w = max(float(max_xy[0] - min_xy[0]), 1e-6)
        box_h = max(float(max_xy[1] - min_xy[1]), 1e-6)
        eye_center = (min_xy + max_xy) / 2.0
        offsets_x.append(float((iris_center[0] - eye_center[0]) / (box_w * 0.5)))
        offsets_y.append(float((iris_center[1] - eye_center[1]) / (box_h * 0.5)))

    gx = float(np.mean(offsets_x))
    gy = float(np.mean(offsets_y))

    if gx < -0.32:
        direction = "LEFT"
    elif gx > 0.32:
        direction = "RIGHT"
    elif gy > 0.38:
        direction = "DOWN"
    elif gy < -0.38:
        direction = "UP"
    else:
        direction = "CENTER"
    return round(gx, 3), round(gy, 3), direction


def _padded_bbox(
    points: np.ndarray,
    frame_shape: Tuple[int, int, int],
    pad_ratio_x: float = 0.35,
    pad_ratio_y: float = 0.65,
) -> Optional[Tuple[int, int, int, int]]:
    h, w = frame_shape[:2]
    x_min, y_min = points[:, 0].min(), points[:, 1].min()
    x_max, y_max = points[:, 0].max(), points[:, 1].max()
    bw = max(x_max - x_min, 8.0)
    bh = max(y_max - y_min, 8.0)
    side = max(bw * (1.0 + 2 * pad_ratio_x), bh * (1.0 + 2 * pad_ratio_y))
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    x1 = max(0, int(cx - side / 2.0))
    y1 = max(0, int(cy - side / 2.0))
    x2 = min(w, int(cx + side / 2.0))
    y2 = min(h, int(cy + side / 2.0))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return None
    return (x1, y1, x2, y2)


def extract_geometric_features(
    landmarks_px: np.ndarray,
    frame_shape: Tuple[int, int, int],
) -> GeometricFeatures:
    """Compute all per-frame geometric features and eye/mouth ROIs from landmarks."""
    left_eye_pts = landmarks_px[LEFT_EYE_IDX, :2]
    right_eye_pts = landmarks_px[RIGHT_EYE_IDX, :2]
    left_ear = compute_ear(left_eye_pts)
    right_ear = compute_ear(right_eye_pts)
    avg_ear = (left_ear + right_ear) / 2.0
    mar = compute_mar(landmarks_px[:, :2])

    pitch, yaw, roll = estimate_head_pose(landmarks_px, frame_shape)
    gx, gy, gaze_dir = estimate_gaze_offset(landmarks_px)

    left_bbox = _padded_bbox(left_eye_pts, frame_shape, 0.40, 0.85)
    right_bbox = _padded_bbox(right_eye_pts, frame_shape, 0.40, 0.85)
    mouth_bbox = _padded_bbox(landmarks_px[MOUTH_ALL_IDX, :2], frame_shape, 0.25, 0.45)

    return GeometricFeatures(
        left_ear=round(left_ear, 4),
        right_ear=round(right_ear, 4),
        avg_ear=round(avg_ear, 4),
        mar=round(mar, 4),
        head_pitch=pitch,
        head_yaw=yaw,
        head_roll=roll,
        gaze_offset_x=gx,
        gaze_offset_y=gy,
        gaze_direction=gaze_dir,
        left_eye_bbox=left_bbox,
        right_eye_bbox=right_bbox,
        mouth_bbox=mouth_bbox,
    )


def crop_roi(
    frame: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]],
) -> Optional[np.ndarray]:
    """Safely crop a bounding box region from a BGR frame."""
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop
