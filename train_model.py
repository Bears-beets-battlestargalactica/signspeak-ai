from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


def main():
    samples_path = Path("gesture_samples/custom_gestures.csv")
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    if not samples_path.exists():
        print("No samples found. Collect samples first.")
        print('Example: python collect_gesture.py --label need_water --message "I need water" --samples 30')
        return

    df = pd.read_csv(samples_path)
    if df.empty or "label" not in df.columns:
        print("Sample file is empty or invalid.")
        return

    y = df["label"]
    X = df.drop(columns=["label"])

    labels = sorted(y.unique())
    print(f"Loaded {len(df)} samples across {len(labels)} gestures:")
    for label in labels:
        print(f"  - {label}: {(y == label).sum()} samples")

    if len(labels) < 2:
        print("You need at least 2 gesture classes to train a classifier.")
        return

    stratify = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify
    )

    model = RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print()
    print("Evaluation:")
    print(classification_report(y_test, preds, zero_division=0))

    model_path = models_dir / "custom_gesture_model.joblib"
    joblib.dump(model, model_path)

    print(f"Saved model to {model_path}")
    print("Now run: python app.py")


if __name__ == "__main__":
    main()
