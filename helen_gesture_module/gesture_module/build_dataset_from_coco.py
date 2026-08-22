"""
Converts a Roboflow-style COCO object-detection export (a flat folder of
images plus one _annotations.coco.json file) into the same landmarks.csv
format that collect_training_data.py produces.

This is the layout you get from Roboflow "COCO" exports, e.g.:

    train/
        I26_jpg.rf.63e2457881e1d6a3c30efd146db8b644.jpg
        J0_jpg.rf.a2e7e5aed5673e411fd1baca0cc34a4a.jpg
        ...
        _annotations.coco.json

The JSON tells us, per image, which letter's bounding box is where.
We crop to that box (with some padding, since a tight box can cut off
part of the hand) before running the hand landmark model - this
matters because these images are often small and the raw MediaPipe
hand *detector* can miss a hand that only fills a small corner of a
416x416 frame.

Usage:
    python -m gesture_module.build_dataset_from_coco path/to/train
    python -m gesture_module.build_dataset_from_coco path/to/valid
    python -m gesture_module.build_dataset_from_coco path/to/test

Run it once per split folder (train/valid/test) that has its own
_annotations.coco.json - they all append to the same data/landmarks.csv.

Notes:
    - Static images can't capture ASL letters that require motion
      (J and Z) - use --skip-labels J Z if you want to exclude them.
    - Roboflow COCO exports usually have category id 0 reserved as a
      background/superclass ("ASL-Letters" or similar) - this script
      skips any category whose name isn't a single letter, so that
      doesn't pollute your labels.
"""

import argparse
import csv
import json
import os

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

from .hand_gesture_recognizer import _normalize_landmarks, DEFAULT_MODELS_DIR

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CSV_PATH = os.path.join(DATA_DIR, "landmarks.csv")

PADDING_FRACTION = 0.35  # extra margin added around each bounding box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_dir", help="Path to a folder containing images + _annotations.coco.json")
    parser.add_argument(
        "--annotations-file", default="_annotations.coco.json",
        help="Name of the COCO annotations file inside split_dir (default: _annotations.coco.json)"
    )
    parser.add_argument(
        "--max-per-label", type=int, default=300,
        help="Cap on how many images to process per label (default: 300)"
    )
    parser.add_argument(
        "--skip-labels", nargs="*", default=[],
        help="Label names to skip, e.g. --skip-labels J Z"
    )
    args = parser.parse_args()

    ann_path = os.path.join(args.split_dir, args.annotations_file)
    if not os.path.exists(ann_path):
        raise FileNotFoundError(f"No annotations file at {ann_path}")

    with open(ann_path, "r") as f:
        coco = json.load(f)

    # category_id -> label name, keeping only single-letter categories
    # (Roboflow often adds a catch-all superclass category we don't want).
    categories = {
        c["id"]: c["name"] for c in coco["categories"]
        if len(c["name"]) == 1 and c["name"].isalpha()
    }

    # image_id -> file_name, width, height
    images_by_id = {img["id"]: img for img in coco["images"]}

    # Group annotations by label, so we can respect --max-per-label
    # and --skip-labels before doing any expensive image processing.
    skip = {s.upper() for s in args.skip_labels}
    by_label = {}
    for ann in coco["annotations"]:
        cat_id = ann["category_id"]
        if cat_id not in categories:
            continue
        label = categories[cat_id].upper()
        if label in skip:
            continue
        img_info = images_by_id.get(ann["image_id"])
        if img_info is None:
            continue
        by_label.setdefault(label, []).append((img_info, ann["bbox"]))

    if not by_label:
        raise ValueError(
            "No usable (single-letter category) annotations found. "
            "Check the categories in your _annotations.coco.json."
        )

    task_path = os.path.join(DEFAULT_MODELS_DIR, "hand_landmarker.task")
    if not os.path.exists(task_path):
        raise FileNotFoundError(
            f"Missing {task_path}. Run `python -m gesture_module.download_models` first."
        )

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=task_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.4,  # lower threshold: cropped images can be small/blurry
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    os.makedirs(DATA_DIR, exist_ok=True)
    file_exists = os.path.exists(CSV_PATH)
    csv_file = open(CSV_PATH, "a", newline="")
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(["label"] + [f"f{i}" for i in range(63)])

    total_written = 0
    total_skipped_no_hand = 0

    for label in sorted(by_label.keys()):
        entries = by_label[label][: args.max_per_label]
        written_for_label = 0

        for img_info, bbox in entries:
            img_path = os.path.join(args.split_dir, img_info["file_name"])
            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w = img.shape[:2]
            x, y, bw, bh = bbox
            pad_x, pad_y = bw * PADDING_FRACTION, bh * PADDING_FRACTION
            x1 = max(0, int(x - pad_x))
            y1 = max(0, int(y - pad_y))
            x2 = min(w, int(x + bw + pad_x))
            y2 = min(h, int(y + bh + pad_y))
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            rgb = crop[:, :, ::-1]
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
        print(f"[{label}] {written_for_label}/{len(entries)} images -> landmarks written")

    csv_file.close()
    landmarker.close()

    print(f"\nDone. Wrote {total_written} rows to {CSV_PATH}.")
    print(f"Skipped {total_skipped_no_hand} images where no hand was detected in the crop.")
    print("\nNext step (after running this on train/valid/test as needed):")
    print("  python -m gesture_module.train_custom_model")


if __name__ == "__main__":
    main()
