# HELEN Gesture & Sign Language Module

A standalone add-on for the HELEN Unified Sensory Bridge project that adds:

1. **Hand gesture recognition** - Thumbs Up/Down, Open Palm, Closed Fist,
   Pointing Up, Victory, ILoveYou. Works immediately, no training needed
   (uses Google's pretrained MediaPipe model).
2. **Custom sign language recognition** - train it on any set of signs you
   want (ASL alphabet, or specific words like HELLO / HELP / THANK YOU /
   YES / NO). You record a couple of minutes of webcam samples per sign
   and it trains a small, fast classifier - no GPU or deep learning
   experience needed.

**This module is fully self-contained.** It does not import, call, or
modify anything in the rest of your HELEN codebase. It reads camera
frames in, returns text strings out. You plug it into your existing
pipeline with 1-2 lines, wherever HELEN currently sends text to its
speech/output system. See `integration_example.py`.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Download the pretrained models (one-time, needs internet)

```bash
python -m gesture_module.download_models
```

This saves `hand_landmarker.task` and `gesture_recognizer.task` into
`models/`.

## 3. Try built-in gesture recognition immediately

```python
import cv2
from gesture_module import HandGestureModule

module = HandGestureModule()
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    text = module.process_frame_to_text(frame)
    if text:
        print(text)   # e.g. "Right hand gesture: Thumb Up"
    cv2.imshow("preview", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
module.close()
```

## 4. (Optional) Train your own signs

If you want actual sign-language words recognized, not just the 7
built-in gestures:

```bash
python -m gesture_module.collect_training_data
```

Follow the prompts: type a label (e.g. `HELLO`), hold that sign in
front of the camera for ~2.5 seconds, repeat for each sign you want
(do each one 3-5 times from different angles/distances for a more
robust model). Then:

```bash
python -m gesture_module.train_custom_model
```

This trains a classifier and saves it to `models/custom_signs.pkl`,
and prints an accuracy report so you can see how well it's working.

Then load it in your module:

```python
module = HandGestureModule(custom_model_path="models/custom_signs.pkl")
```

Now `process_frame_to_text()` will prefer your trained signs over the
built-in gestures whenever it's confident, and fall back to the 7
built-in gestures otherwise.

## 5. Plug it into HELEN

Read `integration_example.py` - it shows two patterns (a background
thread with a queue, or two lines inside HELEN's existing per-frame
loop). Either way, HELEN's existing, working code is untouched; you're
only adding a new, independent source of text alongside whatever it
already produces from speech/object/scene recognition.

## Notes on scaling to real sign language

The custom classifier here recognizes **static hand shapes** (a single
frame) - which covers the ASL alphabet and many single-sign words well.
Full sign language also uses motion, two-hand coordination, and facial
expression as grammar, which a static-frame classifier can't capture.
If you eventually need continuous, sentence-level sign language
translation, the natural next step is to log a short sequence of
landmark frames per sign (instead of one frame) and train a small
sequence model (e.g. an LSTM or a temporal CNN) on those sequences -
the `_normalize_landmarks()` function in `hand_gesture_recognizer.py`
already gives you the per-frame feature vector that such a model would
consume. That's a bigger project; this module gets you a working,
useful subset (common gestures + a vocabulary of static signs) today
without blocking on it.

## File overview

```
gesture_module/
  hand_gesture_recognizer.py   Core HandGestureModule class (the public API)
  download_models.py           One-time download of Google's pretrained models
  collect_training_data.py     Interactive webcam tool to record your signs
  train_custom_model.py        Trains a classifier on recorded signs
models/                        Downloaded + trained model files live here
data/                          Recorded training samples (landmarks.csv)
integration_example.py         Copy-paste patterns for wiring into HELEN
requirements.txt
```
