"""
Core recognizer for the HELEN gesture/sign-language add-on.

Two layers of recognition, both from the same camera frame:

1. Built-in gestures (free, no training needed): Thumbs Up, Thumbs Down,
   Open Palm, Closed Fist, Pointing Up, Victory, ILoveYou.
   Powered by Google's pretrained `gesture_recognizer.task` model.

2. Custom signs (e.g. ASL alphabet, or any set of signs/words you define):
   Powered by hand landmarks (21 3D points per hand) fed into a small
   classifier YOU train with `train_custom_model.py`. Works with any
   vocabulary of static hand shapes you record yourself.

Both layers run off the same MediaPipe GestureRecognizer landmark output,
so there is only one model pass per frame.

This file has no dependency on, and makes no changes to, the rest of the
HELEN codebase. It only needs: opencv-python, mediapipe, numpy, and
(optionally, only for custom signs) scikit-learn + joblib.
"""

from __future__ import annotations

import os
import pickle
import time
from collections import deque, Counter
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

DEFAULT_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")


@dataclass
class GestureResult:
    """One recognized gesture/sign for one hand in one frame."""
    hand: str          # "Left" or "Right"
    kind: str          # "builtin" or "custom_sign"
    label: str         # e.g. "Thumb_Up" or "HELLO"
    confidence: float  # 0.0 - 1.0
    timestamp: float   # time.time() when detected


def _normalize_landmarks(landmarks, handedness: str) -> np.ndarray:
    """
    Turn 21 raw (x, y, z) hand landmarks into a translation- and
    scale-invariant feature vector, so the same trained model works
    regardless of where the hand is in frame or how close it is to
    the camera. Also mirrors left hands onto the right hand's frame
    of reference so you only ever need to train on one hand's shapes.
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

    # Translate so the wrist (landmark 0) is the origin.
    pts -= pts[0]

    # Scale so the distance from wrist to middle-finger MCP (landmark 9)
    # is 1.0 - this cancels out hand size / distance from camera.
    scale = np.linalg.norm(pts[9]) or 1e-6
    pts /= scale

    # Mirror left hands so left- and right-handed signers use the same
    # trained model.
    if handedness == "Left":
        pts[:, 0] *= -1

    return pts.flatten()  # 63 features


class HandGestureModule:
    """
    Drop-in gesture + sign recognizer. Call `process_frame()` once per
    camera frame; it returns a list of GestureResult (possibly empty).

    Example:
        module = HandGestureModule()
        results = module.process_frame(bgr_frame)
        for r in results:
            print(r.hand, r.kind, r.label, r.confidence)
        module.close()
    """

    # Built-in gestures we consider meaningful enough to report.
    # ("None" is what the model returns when no canned gesture matches
    # a recognizable shape - we drop those.)
    _REPORTABLE_BUILTINS = {
        "Thumb_Up", "Thumb_Down", "Open_Palm", "Closed_Fist",
        "Pointing_Up", "Victory", "ILoveYou",
    }

    def __init__(
        self,
        models_dir: str = DEFAULT_MODELS_DIR,
        num_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_builtin_confidence: float = 0.6,
        custom_model_path: Optional[str] = None,
        custom_min_confidence: float = 0.75,
        smoothing_window: int = 5,
    ):
        """
        models_dir: folder containing gesture_recognizer.task
                    (run download_models.py once to populate it)
        custom_model_path: path to a .pkl produced by train_custom_model.py
                    if you've trained your own sign set. Optional - if
                    omitted, only the built-in gestures are recognized.
        smoothing_window: number of recent frames a label must dominate
                    before it's reported, to avoid flicker between
                    similar hand shapes.
        """
        gesture_task_path = os.path.join(models_dir, "gesture_recognizer.task")
        if not os.path.exists(gesture_task_path):
            raise FileNotFoundError(
                f"Missing {gesture_task_path}.\n"
                "Run `python -m gesture_module.download_models` first."
            )

        options = vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=gesture_task_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_detection_confidence,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)

        self.min_builtin_confidence = min_builtin_confidence
        self.custom_min_confidence = custom_min_confidence

        self._custom_clf = None
        self._custom_labels = None
        if custom_model_path:
            self._load_custom_model(custom_model_path)

        # Per-hand rolling history for temporal smoothing.
        self._history = {"Left": deque(maxlen=smoothing_window), "Right": deque(maxlen=smoothing_window)}

        # For debouncing text output (see process_frame_to_text).
        self._last_spoken_label = {"Left": None, "Right": None}

    def _load_custom_model(self, path: str) -> None:
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        self._custom_clf = bundle["classifier"]
        self._custom_labels = bundle["labels"]  # list[str], index -> label name

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def process_frame(self, frame_bgr: np.ndarray) -> List[GestureResult]:
        """
        frame_bgr: a single camera frame as a numpy array in BGR order
                   (this is exactly what cv2.VideoCapture().read() gives you).

        Returns a list of GestureResult, one per detected hand that has
        a confident, temporally-stable label this frame. Usually 0, 1,
        or 2 results (HELEN presumably needs at most a couple of hands
        recognized at once).
        """
        rgb = frame_bgr[:, :, ::-1]  # BGR -> RGB, no copy needed for mediapipe.Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        result = self._recognizer.recognize(mp_image)

        now = time.time()
        outputs: List[GestureResult] = []

        if not result.hand_landmarks:
            # No hands: decay history so a hand re-entering frame doesn't
            # instantly inherit a stale label.
            for hand in self._history:
                self._history[hand].clear()
            return outputs

        for i, landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[i][0].category_name  # "Left" / "Right"

            label, confidence, kind = self._classify_hand(
                landmarks,
                result.gestures[i] if result.gestures else [],
                handedness,
            )
            if label is None:
                continue

            # Temporal smoothing: only report a label once it's the
            # majority vote over the recent window.
            self._history[handedness].append(label)
            if len(self._history[handedness]) < self._history[handedness].maxlen:
                continue
            majority_label, count = Counter(self._history[handedness]).most_common(1)[0]
            if majority_label != label or count < (self._history[handedness].maxlen // 2 + 1):
                continue

            outputs.append(GestureResult(
                hand=handedness, kind=kind, label=label,
                confidence=confidence, timestamp=now,
            ))

        return outputs

    def _classify_hand(self, landmarks, builtin_gestures, handedness):
        """
        Decide the best label for one hand: prefer a confident custom
        sign if a custom model is loaded, else fall back to the
        built-in canned gesture.
        """
        # Try the custom sign classifier first, if available.
        if self._custom_clf is not None:
            features = _normalize_landmarks(landmarks, handedness).reshape(1, -1)
            proba = self._custom_clf.predict_proba(features)[0]
            best_idx = int(np.argmax(proba))
            best_conf = float(proba[best_idx])
            if best_conf >= self.custom_min_confidence:
                return self._custom_labels[best_idx], best_conf, "custom_sign"

        # Fall back to built-in canned gestures.
        if builtin_gestures:
            top = builtin_gestures[0]
            if top.category_name in self._REPORTABLE_BUILTINS and top.score >= self.min_builtin_confidence:
                return top.category_name, float(top.score), "builtin"

        return None, 0.0, None

    # ------------------------------------------------------------------
    # Convenience wrapper: turns results straight into a sentence,
    # so HELEN's existing text/speech output can just consume a string.
    # ------------------------------------------------------------------
    def process_frame_to_text(self, frame_bgr: np.ndarray) -> Optional[str]:
        """
        Same as process_frame(), but collapses the result into a single
        human-readable sentence, and only returns a new sentence when
        the detected label actually changes (so you don't re-announce
        "Thumbs Up" every single frame while the hand is held still).

        Returns None when there's nothing new to say.
        """
        results = self.process_frame(frame_bgr)
        if not results:
            return None

        phrases = []
        for r in results:
            if self._last_spoken_label.get(r.hand) == r.label:
                continue  # already announced, hand hasn't changed sign
            self._last_spoken_label[r.hand] = r.label
            if r.kind == "custom_sign":
                phrases.append(f"Sign detected: {r.label}")
            else:
                phrases.append(f"{r.hand} hand gesture: {r.label.replace('_', ' ')}")

        return ". ".join(phrases) if phrases else None

    def close(self) -> None:
        self._recognizer.close()
