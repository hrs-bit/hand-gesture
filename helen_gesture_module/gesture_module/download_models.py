"""
Downloads the two Google MediaPipe model files this module needs.

Run this once, before using HandGestureModule:

    python -m gesture_module.download_models

It saves both files into the `models/` folder next to this package
(created automatically). Requires an internet connection; the files
together are small (a few MB).
"""

import os
import urllib.request

MODEL_URLS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "gesture_recognizer.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
    ),
}

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def download_all(dest_dir: str = MODELS_DIR) -> None:
    os.makedirs(dest_dir, exist_ok=True)
    for filename, url in MODEL_URLS.items():
        dest_path = os.path.join(dest_dir, filename)
        if os.path.exists(dest_path):
            print(f"[skip] {filename} already exists at {dest_path}")
            continue
        print(f"[download] {filename} ...")
        urllib.request.urlretrieve(url, dest_path)
        print(f"[done] saved to {dest_path}")


if __name__ == "__main__":
    download_all()
