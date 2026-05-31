import time
from collections import deque

import cv2
import mediapipe as mp

from ai_polish import polish_message
from custom_gesture_model import CustomGestureRecognizer
from gesture_engine import GESTURE_TO_TEXT, classify_gesture
from history import ChatHistory
from speech import TextToSpeech


APP_TITLE = "SignSpeak AI - Gesture Controlled Chat"
MAX_CHAT_MESSAGES = 8


def draw_chat_panel(frame, messages, current_raw_phrase, speech_enabled=True):
    h, w, _ = frame.shape

    panel_x1 = int(w * 0.58)
    panel_y1 = 20
    panel_x2 = w - 20
    panel_y2 = h - 20

    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(frame, "Gesture Chat", (panel_x1 + 15, panel_y1 + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    speech_status = "Speech: ON" if speech_enabled else "Speech: OFF"
    cv2.putText(frame, speech_status, (panel_x1 + 15, panel_y1 + 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 220, 255), 1)

    cv2.putText(frame, "Current phrase:", (panel_x1 + 15, panel_y1 + 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    cv2.putText(frame, current_raw_phrase[-35:] if current_raw_phrase else "-",
                (panel_x1 + 15, panel_y1 + 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1)

    cv2.putText(frame, "Sent messages:", (panel_x1 + 15, panel_y1 + 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    y = panel_y1 + 180
    for msg in list(messages)[-MAX_CHAT_MESSAGES:]:
        wrapped = [msg[i:i+36] for i in range(0, len(msg), 36)]
        for line in wrapped[:2]:
            cv2.putText(frame, line, (panel_x1 + 15, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            y += 24
        y += 8

    instructions = [
        "SPACE: add gesture once",
        "S: send + speak + save",
        "C: clear phrase",
        "T: toggle speech",
        "H: clear history",
        "Q/ESC: quit",
    ]
    y = panel_y2 - 120
    for item in instructions:
        cv2.putText(frame, item, (panel_x1 + 15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 200, 200), 1)
        y += 20


def main():
    print("Starting SignSpeak AI app...")
    print("Click the webcam window once before using SPACE/S/C/T/H/Q.")

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam. Try changing cv2.VideoCapture(0) to cv2.VideoCapture(1).")
        return

    chat_messages = deque(maxlen=MAX_CHAT_MESSAGES)
    phrase_parts = []
    tts = TextToSpeech()
    speech_enabled = True
    history = ChatHistory()
    custom_recognizer = CustomGestureRecognizer()

    if custom_recognizer.is_ready:
        print("Custom gesture model is active.")
    else:
        print("No custom model found. Using built-in gestures only.")

    with mp_hands.Hands(
        model_complexity=0,
        max_num_hands=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.65,
    ) as hands:
        while True:
            success, frame = cap.read()
            if not success:
                print("Could not read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            gesture_key = "none"
            detected_label = "No hand detected"
            current_detected_text = None

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                )

                custom_prediction = custom_recognizer.predict(hand_landmarks.landmark)

                if custom_prediction:
                    custom_label, custom_message, confidence = custom_prediction
                    gesture_key = f"custom:{custom_label}"
                    detected_label = f"Custom: {custom_label} ({confidence:.2f})"
                    current_detected_text = custom_message
                else:
                    gesture_key, detected_label = classify_gesture(hand_landmarks.landmark)
                    current_detected_text = GESTURE_TO_TEXT.get(gesture_key)

            current_phrase = " ".join(phrase_parts)

            cv2.putText(frame, APP_TITLE, (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            cv2.putText(frame, f"Detected: {detected_label}", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 255, 100), 2)

            if current_detected_text:
                cv2.putText(frame, f"Press SPACE to add: {current_detected_text[:45]}", (20, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 255), 2)

            draw_chat_panel(frame, chat_messages, current_phrase, speech_enabled)

            cv2.imshow(APP_TITLE, frame)

            key = cv2.waitKeyEx(25)

            if key != -1:
                try:
                    key_char = chr(key & 0xFF).lower()
                except ValueError:
                    key_char = ""

                if key_char == "q" or key == 27:
                    break

                if key == 32:
                    if current_detected_text:
                        phrase_parts.append(current_detected_text)
                        print(f"Added: {current_detected_text}")
                    else:
                        print("No recognized gesture to add.")

                if key_char == "c":
                    phrase_parts.clear()
                    print("Current phrase cleared.")

                if key_char == "t":
                    speech_enabled = not speech_enabled
                    print(f"Speech {'enabled' if speech_enabled else 'disabled'}.")

                if key_char == "h":
                    history.clear()
                    chat_messages.clear()
                    print("Chat history cleared.")

                if key_char == "s":
                    raw = " ".join(phrase_parts).strip()
                    if raw:
                        final_message = polish_message(raw)
                        chat_messages.append(f"You: {final_message}")
                        history.save_message("You", final_message)
                        print(f"You: {final_message}")
                        print("Saved to chat_history.txt")

                        if speech_enabled:
                            tts.speak(final_message)

                        phrase_parts.clear()
                    else:
                        print("Nothing to send yet.")

    tts.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
