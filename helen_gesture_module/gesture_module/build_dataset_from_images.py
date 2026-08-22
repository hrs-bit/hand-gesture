"""
Converts an existing image dataset (e.g. a downloaded ASL alphabet
dataset) into the same landmarks.csv format that collect_training_data.py
produces - so you can train on public data instead of (or in addition
to) recording your own.

Expected input layout (this is how most Kaggle ASL datasets are
organized):

    some_dataset_folder/
        A/
            img1.jpg
            img2.jpg
            ...
        B/
            img1.jpg
            ...
        ...

Each subfolder name becomes the label. Any image format OpenCV can
read (jpg, png, ...) is fine.

Usage:
    python -m gesture_module.build_dataset_from_images path/to/some_dataset_folder

This appends to data/landmarks.csv, so you can also run your own
collect_training_data.py session before or after and combine both
sources - train_custom_model.py doesn't care where the rows came from.

Notes:
    - Images where no hand is detected are skipped (printed as a count
      at the end) - this is normal for a few noisy images in any dataset.
    - Static images can't capture ASL letters that require motion
      (J and Z) - skip those folders, or expect them to train poorly.
    - Processing tens of thousands of images takes a while (a few
      images per second on CPU) - consider starting with a subset
      per letter (a few hundred images each is plenty) rather than
      pointing this at an entire 87,000-image dataset.
"""

import argparse
import csv
import os

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

from .hand_gesture_recognizer import _normalize_landmarks, DEFAULT_MODELS_DIR

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CSV_PATH = os.path.join(DATA_DIR, "landmarks.csv")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", help="Path to the folder-per-label image dataset")
    parser.add_argument(
        "--max-per-label", type=int, default=300,
        help="Cap on how many images to process per label folder (default: 300, plenty for a good classifier)"
    )
    parser.add_argument(
        "--skip-labels", nargs="*", default=[],
        help="Label folder names to skip, e.g. --skip-labels J Z nothing del space"
    )
    args = parser.parse_args()

    task_path = os.path.join(DEFAULT_MODELS_DIR, "hand_landmarker.task")
    if not os.path.exists(task_path):
        raise FileNotFoundError(
            f"Missing {task_path}. Run `python -m gesture_module.download_models` first."
        )

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=task_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    os.makedirs(DATA_DIR, exist_ok=True)
    file_exists = os.path.exists(CSV_PATH)
    csv_file = open(CSV_PATH, "a", newline="")
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(["label"] + [f"f{i}" for i in range(63)])

    skip = {s.upper() for s in args.skip_labels}
    total_written = 0
    total_skipped_no_hand = 0

    label_dirs = sorted(
        d for d in os.listdir(args.dataset_dir)
        if os.path.isdir(os.path.join(args.dataset_dir, d))
    )
    if not label_dirs:
        raise ValueError(f"No subfolders found in {args.dataset_dir} - check the path.")

    for label in label_dirs:
        if label.upper() in skip:
            print(f"[skip] {label} (in --skip-labels)")
            continue

        label_path = os.path.join(args.dataset_dir, label)
        files = [
            f for f in sorted(os.listdir(label_path))
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
        ][: args.max_per_label]

        written_for_label = 0
        for fname in files:
            img_path = os.path.join(label_path, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue

            rgb = img[:, :, ::-1]
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb.copy())
            result = landmarker.detect(mp_image)

            if not result.hand_landmarks:
                total_skipped_no_hand += 1
                continue

            handedness = result.handedness[0][0].category_name
            features = _normalize_landmarks(result.hand_landmarks[0], handedness)
            writer.writerow([label] + features.tolist())
            written_for_label += 1

        total_written += written_for_label
        print(f"[{label}] {written_for_label}/{len(files)} images -> landmarks written")

    csv_file.close()
    landmarker.close()

    print(f"\nDone. Wrote {total_written} rows to {CSV_PATH}.")
    print(f"Skipped {total_skipped_no_hand} images where no hand was detected.")
    print("\nNext step: python -m gesture_module.train_custom_model")


if __name__ == "__main__":
    main()
