"""
Interactive tool to record training samples for your OWN sign vocabulary
(e.g. ASL alphabet letters, or words like "HELLO", "HELP", "THANK YOU" -
whatever HELEN's users need most).

This only needs to be run once (or whenever you want to add more signs).
It does not touch any other part of HELEN.

Usage:
    python -m gesture_module.collect_training_data

Then, at the "Label> " prompt in the terminal:
    - Type a label (e.g. HELLO) and press Enter.
    - A window opens; hold the sign steady in front of the webcam for
      ~2.5 seconds while it captures samples, then it closes automatically.
    - Repeat for each sign. Do this a few times per sign from slightly
      different angles/distances for a more robust model.
    - Type 'done' at the prompt to finish.

Output: data/landmarks.csv - one row per captured sample:
    label, f0, f1, ..., f62   (63 normalized landmark features)
"""

import csv
import os
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

from .hand_gesture_recognizer import _normalize_landmarks, DEFAULT_MODELS_DIR

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CSV_PATH = os.path.join(DATA_DIR, "landmarks.csv")

RECORDING_SECONDS = 2.5
WINDOW_NAME = "HELEN sign data collector"


def record_one_label(cap, recognizer, writer, label: str) -> int:
    """Show a live window and capture samples for `label` for a fixed
    duration. Returns the number of samples captured."""
    deadline = time.time() + RECORDING_SECONDS
    count = 0
    while time.time() < deadline:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        rgb = frame[:, :, ::-1]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb.copy())
        result = recognizer.recognize(mp_image)

        display = frame.copy()
        seconds_left = max(0, deadline - time.time())
        cv2.putText(display, f"RECORDING '{label}'  {seconds_left:0.1f}s left  ({count} samples)",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        if result.hand_landmarks:
            for lm in result.hand_landmarks[0]:
                x, y = int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])
                cv2.circle(display, (x, y), 3, (0, 255, 0), -1)

            handedness = result.handedness[0][0].category_name
            features = _normalize_landmarks(result.hand_landmarks[0], handedness)
            writer.writerow([label] + features.tolist())
            count += 1

        cv2.imshow(WINDOW_NAME, display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    return count


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    task_path = os.path.join(DEFAULT_MODELS_DIR, "gesture_recognizer.task")
    if not os.path.exists(task_path):
        raise FileNotFoundError(
            f"Missing {task_path}. Run `python -m gesture_module.download_models` first."
        )

    options = vision.GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=task_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.6,
    )
    recognizer = vision.GestureRecognizer.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        recognizer.close()
        raise RuntimeError("Could not open webcam (index 0). Check your camera connection.")

    file_exists = os.path.exists(CSV_PATH)
    csv_file = open(CSV_PATH, "a", newline="")
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(["label"] + [f"f{i}" for i in range(63)])

    print("=" * 60)
    print("HELEN sign-language data collector")
    print("Type a label and press Enter to record ~2.5s of samples.")
    print("Type 'done' when you've recorded all the signs you need.")
    print("=" * 60)

    try:
        while True:
            label = input("Label> ").strip()
            if not label:
                continue
            if label.lower() == "done":
                break
            n = record_one_label(cap, recognizer, writer, label)
            csv_file.flush()
            print(f"  -> captured {n} samples for '{label}'")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.close()
        csv_file.close()
        print(f"Saved data to {CSV_PATH}")


if __name__ == "__main__":
    main()
