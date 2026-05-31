import json
from pathlib import Path
from typing import Optional, Tuple

import joblib

from landmark_utils import normalize_landmarks


class CustomGestureRecognizer:
    def __init__(
        self,
        model_path: str = "models/custom_gesture_model.joblib",
        messages_path: str = "gesture_samples/gesture_messages.json",
        confidence_threshold: float = 0.55,
    ):
        self.model_path = Path(model_path)
        self.messages_path = Path(messages_path)
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.messages = {}
        self.load()

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def load(self):
        if self.model_path.exists():
            try:
                self.model = joblib.load(self.model_path)
                print(f"Loaded custom gesture model: {self.model_path}")
            except Exception as exc:
                print(f"Could not load custom gesture model: {exc}")

        if self.messages_path.exists():
            try:
                self.messages = json.loads(self.messages_path.read_text())
            except Exception as exc:
                print(f"Could not load gesture messages: {exc}")

    def predict(self, landmarks) -> Optional[Tuple[str, str, float]]:
        if self.model is None:
            return None

        features = normalize_landmarks(landmarks)

        try:
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba([features])[0]
                best_i = int(probs.argmax())
                confidence = float(probs[best_i])
                label = str(self.model.classes_[best_i])
            else:
                label = str(self.model.predict([features])[0])
                confidence = 1.0
        except Exception as exc:
            print(f"Custom prediction failed: {exc}")
            return None

        if confidence < self.confidence_threshold:
            return None

        message = self.messages.get(label, label.replace("_", " "))
        return label, message, confidence
