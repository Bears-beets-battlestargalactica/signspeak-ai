import math
from typing import Dict, Tuple

TIP_IDS = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}

PIP_IDS = {
    "index": 6,
    "middle": 10,
    "ring": 14,
    "pinky": 18,
}

MCP_IDS = {
    "thumb": 2,
    "index": 5,
    "middle": 9,
    "ring": 13,
    "pinky": 17,
}

WRIST_ID = 0


def _dist(a, b) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def _finger_is_up(landmarks, finger: str) -> bool:
    wrist = landmarks[WRIST_ID]

    if finger == "thumb":
        thumb_tip = landmarks[TIP_IDS["thumb"]]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[MCP_IDS["thumb"]]

        extended_by_distance = _dist(thumb_tip, wrist) > _dist(thumb_mcp, wrist) * 1.18
        not_folded = _dist(thumb_tip, thumb_mcp) > _dist(thumb_ip, thumb_mcp) * 1.08
        return extended_by_distance and not_folded

    tip = landmarks[TIP_IDS[finger]]
    pip = landmarks[PIP_IDS[finger]]
    mcp = landmarks[MCP_IDS[finger]]

    above_pip = tip.y < pip.y
    farther_than_mcp = _dist(tip, wrist) > _dist(mcp, wrist) * 1.08

    return above_pip and farther_than_mcp


def _finger_folded(landmarks, finger: str) -> bool:
    if finger == "thumb":
        return not _finger_is_up(landmarks, "thumb")

    tip = landmarks[TIP_IDS[finger]]
    pip = landmarks[PIP_IDS[finger]]
    return tip.y >= pip.y - 0.025


def get_finger_states(landmarks) -> Dict[str, bool]:
    return {
        "thumb": _finger_is_up(landmarks, "thumb"),
        "index": _finger_is_up(landmarks, "index"),
        "middle": _finger_is_up(landmarks, "middle"),
        "ring": _finger_is_up(landmarks, "ring"),
        "pinky": _finger_is_up(landmarks, "pinky"),
    }


def classify_gesture(landmarks) -> Tuple[str, str]:
    states = get_finger_states(landmarks)

    thumb = states["thumb"]
    index = states["index"]
    middle = states["middle"]
    ring = states["ring"]
    pinky = states["pinky"]

    extended_count = sum(states.values())

    if extended_count >= 4:
        return "hello", "Open Palm / Hello"

    if not thumb and not index and not middle and not ring and not pinky:
        return "stop", "Fist / Stop"

    if index and middle and not ring and not pinky:
        return "thanks", "Peace / Thank you"

    if thumb and not index and not middle and not ring and not pinky:
        return "yes", "Thumbs Up / Yes"

    if thumb and pinky and not index and not middle and not ring:
        return "call_me", "Shaka / Call me"

    middle_folded = _finger_folded(landmarks, "middle")
    ring_folded = _finger_folded(landmarks, "ring")
    pinky_folded = _finger_folded(landmarks, "pinky")

    if index and middle_folded and ring_folded and pinky_folded:
        return "help", "One Finger / Help"

    return "unknown", "Unknown"


GESTURE_TO_TEXT = {
    "hello": "Hello",
    "yes": "Yes, that sounds good",
    "thanks": "Thank you",
    "stop": "Stop",
    "help": "Can you help me?",
    "call_me": "Please call me",
}
