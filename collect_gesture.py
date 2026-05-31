import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp

from landmark_utils import flatten_landmarks_for_csv


def main():
    parser = argparse.ArgumentParser(description="Collect custom gesture samples for SignSpeak AI.")
    parser.add_argument("--label", required=True, help="Gesture label, e.g., need_water")
    parser.add_argument("--message", required=True, help="Message this gesture should produce")
    parser.add_argument("--samples", type=int, default=30, help="Number of samples to collect")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    label = args.label.strip().lower().replace(" ", "_")
    message = args.message.strip()

    samples_dir = Path("gesture_samples")
    samples_dir.mkdir(exist_ok=True)

    csv_path = samples_dir / "custom_gestures.csv"
    messages_path = samples_dir / "gesture_messages.json"

    messages = json.loads(messages_path.read_text()) if messages_path.exists() else {}
    messages[label] = message
    messages_path.write_text(json.dumps(messages, indent=2))

    file_exists = csv_path.exists()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Could not open webcam. Try --camera 1.")
        return

    collected = 0
    auto_mode = False
    last_capture = 0.0

    print(f"Collecting label: {label}")
    print(f"Message: {message}")
    print("SPACE = capture one sample | A = auto capture | Q/ESC = quit")

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["label"] + [f"f{i}" for i in range(63)])

        with mp_hands.Hands(
            model_complexity=0,
            max_num_hands=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.65,
        ) as hands:
            while collected < args.samples:
                ok, frame = cap.read()
                if not ok:
                    print("Could not read webcam frame.")
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                features = None
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    features = flatten_landmarks_for_csv(hand.landmark)

                cv2.putText(frame, f"Collecting: {label}", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                cv2.putText(frame, f"Samples: {collected}/{args.samples}", (20, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 100), 2)
                cv2.putText(frame, "SPACE: capture | A: auto | Q/ESC: quit",
                            (20, frame.shape[0] - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)

                if auto_mode:
                    cv2.putText(frame, "AUTO MODE ON", (20, 115),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 255), 2)

                cv2.imshow("SignSpeak AI - Collect Custom Gesture", frame)
                key = cv2.waitKeyEx(25)

                key_char = ""
                if key != -1:
                    try:
                        key_char = chr(key & 0xFF).lower()
                    except ValueError:
                        key_char = ""

                if key_char == "q" or key == 27:
                    break

                if key_char == "a":
                    auto_mode = not auto_mode
                    print(f"Auto mode {'ON' if auto_mode else 'OFF'}")

                should_capture = key == 32

                if auto_mode and features is not None:
                    now = time.time()
                    if now - last_capture > 0.18:
                        should_capture = True
                        last_capture = now

                if should_capture:
                    if features is None:
                        print("No hand detected. Sample not captured.")
                        continue
                    writer.writerow([label] + features)
                    collected += 1
                    print(f"Captured {collected}/{args.samples}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved samples to {csv_path}")
    print(f"Saved gesture messages to {messages_path}")


if __name__ == "__main__":
    main()
