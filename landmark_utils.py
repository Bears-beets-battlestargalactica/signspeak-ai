from typing import List


def normalize_landmarks(landmarks) -> List[float]:
    """
    Convert 21 MediaPipe hand landmarks into a normalized 63-value vector.

    Normalization makes the model less sensitive to hand size and position.
    """
    wrist = landmarks[0]
    raw = []

    for lm in landmarks:
        raw.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])

    max_abs = max(abs(v) for v in raw) or 1.0
    return [v / max_abs for v in raw]


def flatten_landmarks_for_csv(landmarks) -> List[float]:
    return normalize_landmarks(landmarks)
