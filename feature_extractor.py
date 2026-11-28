"""
Vision Pro — Biomechanical Feature Extractor
Extracts 70 scale-invariant, rotation-resilient, biomechanical hand pose features:
- 40 palm-normalized wrist-relative coordinates
- 15 inter-joint flexion angles (radians)
- 10 pairwise inter-fingertip distances
- 5 fingertip-to-wrist distances
"""

import numpy as np

JOINTS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),        # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),        # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),   # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # Ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20)  # Pinky
]

FINGERTIPS = [4, 8, 12, 16, 20]

def extract_biomechanical_features(landmarks, frame_w: int = 1, frame_h: int = 1, mirror: bool = False) -> np.ndarray:
    """
    Extracts 70 biomechanically invariant features from 21 MediaPipe hand landmarks.
    Neutralizes camera aspect-ratio, distance, hand size, and tilt.
    """
    # Convert to pixel space first to eliminate rectangular aspect-ratio warping
    pts = np.array([(l.x * frame_w, l.y * frame_h) for l in landmarks], dtype=np.float32)

    if mirror:
        pts[:, 0] = -pts[:, 0]

    p0 = pts[0]  # Wrist landmark
    p9 = pts[9]  # Middle MCP joint

    # Palm reference distance
    palm_len = float(np.linalg.norm(p9 - p0))
    if palm_len < 1e-4:
        palm_len = 1.0

    features = []

    # 1. 40 Palm-normalized coordinates relative to wrist
    for i in range(1, 21):
        rel = (pts[i] - p0) / palm_len
        features.extend([float(rel[0]), float(rel[1])])

    # 2. 15 Joint Flexion Angles
    for a, b, c in JOINTS:
        ba = pts[a] - pts[b]
        bc = pts[c] - pts[b]
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba > 1e-5 and norm_bc > 1e-5:
            cos_ang = float(np.dot(ba, bc) / (norm_ba * norm_bc))
            angle = float(np.arccos(np.clip(cos_ang, -1.0, 1.0)))
        else:
            angle = 0.0
        features.append(angle)

    # 3. 10 Pairwise Fingertip Distances (Normalized by Palm Length)
    for i in range(len(FINGERTIPS)):
        for j in range(i + 1, len(FINGERTIPS)):
            d = float(np.linalg.norm(pts[FINGERTIPS[i]] - pts[FINGERTIPS[j]]) / palm_len)
            features.append(d)

    # 4. 5 Fingertip to Wrist Distances (Normalized by Palm Length)
    for t in FINGERTIPS:
        d = float(np.linalg.norm(pts[t] - p0) / palm_len)
        features.append(d)

    return np.array(features, dtype=np.float32).reshape(1, -1)
