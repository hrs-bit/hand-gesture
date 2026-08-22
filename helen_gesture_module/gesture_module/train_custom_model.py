"""
Trains a small classifier on the landmark samples recorded by
collect_training_data.py, and saves it for HandGestureModule to load.

Usage:
    python -m gesture_module.train_custom_model

Reads:  data/landmarks.csv
Writes: models/custom_signs.pkl
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "landmarks.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "custom_signs.pkl")


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"No training data at {CSV_PATH}.\n"
            "Run `python -m gesture_module.collect_training_data` first."
        )

    df = pd.read_csv(CSV_PATH)
    labels = sorted(df["label"].unique().tolist())
    label_to_idx = {label: i for i, label in enumerate(labels)}

    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].map(label_to_idx).values

    counts = df["label"].value_counts()
    print("Samples per label:")
    print(counts)
    if counts.min() < 10:
        print(
            "\nWarning: at least one label has very few samples. "
            "Consider recording more with collect_training_data.py "
            "for a more reliable model.\n"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if counts.min() >= 2 else None
    )

    clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
    clf.fit(X_train, y_train)

    if len(X_test) > 0:
        y_pred = clf.predict(X_test)
        print("\nHold-out evaluation:")
        print(classification_report(y_test, y_pred, target_names=labels, zero_division=0))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"classifier": clf, "labels": labels}, f)

    print(f"Saved trained model to {MODEL_PATH}")
    print(f"Labels: {labels}")


if __name__ == "__main__":
    main()
