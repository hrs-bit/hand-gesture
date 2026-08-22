import cv2
import numpy as np
import pickle
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from gesture_module.hand_gesture_recognizer import _normalize_landmarks, DEFAULT_MODELS_DIR
import os

with open("models/custom_signs.pkl", "rb") as f:
    bundle = pickle.load(f)
clf, labels = bundle["classifier"], bundle["labels"]

task_path = os.path.join(DEFAULT_MODELS_DIR, "gesture_recognizer.task")
options = vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=task_path),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)
recognizer = vision.GestureRecognizer.create_from_options(options)

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = frame[:, :, ::-1]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = recognizer.recognize(mp_image)

    if result.hand_landmarks:
        handedness = result.handedness[0][0].category_name
        features = _normalize_landmarks(result.hand_landmarks[0], handedness).reshape(1, -1)
        proba = clf.predict_proba(features)[0]
        top3_idx = np.argsort(proba)[::-1][:3]
        print(" | ".join(f"{labels[i]}: {proba[i]:.2f}" for i in top3_idx))

    cv2.imshow("debug", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
recognizer.close()
