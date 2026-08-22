import cv2
import numpy as np
import pickle
import os
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from gesture_module.hand_gesture_recognizer import _normalize_landmarks, DEFAULT_MODELS_DIR

# ---- EDIT THIS: your list of signs ----
# Split into 3 sets so you can collect data across separate sessions.
# Excluded from your reference images: two-hand gestures (heart hands, praying,
# handshake, applause) and motion-only gestures (wave/hello, farewell, come here) -
# a single still frame of one hand can't distinguish those from a static "stop" palm.

SET_1 = ["thumbs_up", "thumbs_down", "ok_sign", "peace_sign", "fist", "stop"]
SET_2 = ["pointing", "rock_on", "shaka_sign", "vulcan_salute"]
SET_3 = ["i_love_you", "pinched_fingers", "fingers_crossed"]

LABELS = SET_1 + SET_2 + SET_3
# ----------------------------------------

TARGET_SAMPLES_PER_LABEL = 150
SAMPLE_EVERY_N_FRAMES = 3  # avoid near-duplicate frames while holding a pose
DATASET_PATH = "data/gesture_dataset.pkl"

os.makedirs("data", exist_ok=True)

# Load existing dataset if present, so you can add more labels later
if os.path.exists(DATASET_PATH):
    with open(DATASET_PATH, "rb") as f:
        dataset = pickle.load(f)
    X, y = dataset["X"], dataset["y"]
    print(f"Loaded existing dataset: {len(y)} samples")
else:
    X, y = [], []

task_path = os.path.join(DEFAULT_MODELS_DIR, "gesture_recognizer.task")
options = vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=task_path),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)
recognizer = vision.GestureRecognizer.create_from_options(options)

cap = cv2.VideoCapture(0)
label_idx = 0
recording = False
frame_count = 0

print("Controls: [r] toggle recording  [n]/[p] next/prev label  [q] save & quit")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = frame[:, :, ::-1]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = recognizer.recognize(mp_image)

    current_label = LABELS[label_idx]
    count_for_label = sum(1 for lbl in y if lbl == current_label)

    if result.hand_landmarks and result.handedness:
        handedness = result.handedness[0][0].category_name
        frame_count += 1
        if recording and frame_count % SAMPLE_EVERY_N_FRAMES == 0:
            features = _normalize_landmarks(result.hand_landmarks[0], handedness)
            X.append(features)
            y.append(current_label)
            count_for_label += 1

    status = "RECORDING" if recording else "paused"
    color = (0, 0, 255) if recording else (0, 255, 0)
    cv2.putText(frame, f"Label: {current_label} ({count_for_label}/{TARGET_SAMPLES_PER_LABEL})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"[{label_idx + 1}/{len(LABELS)}]", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("collect_signs", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        recording = not recording
    elif key == ord("n"):
        label_idx = (label_idx + 1) % len(LABELS)
        recording = False
    elif key == ord("p"):
        label_idx = (label_idx - 1) % len(LABELS)
        recording = False

cap.release()
cv2.destroyAllWindows()
recognizer.close()

with open(DATASET_PATH, "wb") as f:
    pickle.dump({"X": X, "y": y}, f)

print(f"Saved {len(y)} total samples to {DATASET_PATH}")
for lbl in LABELS:
    print(f"  {lbl}: {sum(1 for l in y if l == lbl)} samples")
