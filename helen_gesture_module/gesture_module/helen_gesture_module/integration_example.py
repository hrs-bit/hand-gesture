"""
HOW TO PLUG THIS INTO HELEN WITHOUT TOUCHING ITS EXISTING CODE
================================================================

HELEN already has a loop somewhere that grabs camera frames and runs
its scene/object/speech pipeline. You do NOT need to edit that file.
Instead, run gesture recognition as its own background thread that
reads from the SAME camera (or a second camera) and drops results into
a thread-safe queue. Wherever HELEN currently sends text to
speech/output, just also drain this queue and speak/display whatever
comes out of it - one or two extra lines, nothing else.

Two integration patterns are shown below. Pick whichever fits how
HELEN is structured; both leave the existing pipeline completely alone.
"""

import queue
import threading
import time

import cv2

from gesture_module import HandGestureModule


# ---------------------------------------------------------------------
# PATTERN A: fully independent thread + output queue
#
# Use this if HELEN's main loop is not easily interruptible, or if you
# want gesture recognition to run at its own pace on its own thread.
# ---------------------------------------------------------------------

gesture_output_queue: "queue.Queue[str]" = queue.Queue()


def gesture_worker(camera_index: int = 0, custom_model_path: str = None, stop_event: threading.Event = None):
    """Runs forever (until stop_event is set), pushing recognized
    gesture/sign text onto gesture_output_queue. Run this in a thread
    alongside whatever HELEN already does - it does not import or
    touch any HELEN module."""
    module = HandGestureModule(custom_model_path=custom_model_path)
    cap = cv2.VideoCapture(camera_index)
    stop_event = stop_event or threading.Event()

    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            text = module.process_frame_to_text(frame)
            if text:
                gesture_output_queue.put(text)

            time.sleep(0.01)  # small yield; tune to your CPU budget
    finally:
        cap.release()
        module.close()


def run_pattern_a_demo():
    stop_event = threading.Event()
    t = threading.Thread(target=gesture_worker, args=(0, None, stop_event), daemon=True)
    t.start()

    print("Listening for gestures. Ctrl+C to stop.")
    try:
        while True:
            # This is the ONE line you add to HELEN's existing output
            # loop: check the queue, and if there's something, hand it
            # to whatever HELEN already uses for speech/text output.
            try:
                message = gesture_output_queue.get(timeout=0.5)
                print(f"[HELEN would speak]: {message}")
                # e.g. helen_existing_tts.speak(message)
            except queue.Empty:
                pass
    except KeyboardInterrupt:
        stop_event.set()
        t.join()


# ---------------------------------------------------------------------
# PATTERN B: called directly from HELEN's existing per-frame loop
#
# Use this if HELEN already has a `while True: frame = cap.read() ...`
# loop and you can add two lines inside it, without changing any of
# the logic already there.
# ---------------------------------------------------------------------

def pattern_b_snippet():
    """
    Pseudocode showing the two lines to add to HELEN's existing loop.
    Nothing else in that loop needs to change.
    """
    gesture_module = HandGestureModule()  # create once, before the loop

    # --- inside HELEN's existing "while True:" loop, wherever a frame
    #     called `frame` is already available: ---
    #
    #     gesture_text = gesture_module.process_frame_to_text(frame)
    #     if gesture_text:
    #         existing_output_function(gesture_text)   # reuse HELEN's own
    #                                                    # speech/text output
    #
    # That's it - two lines, no changes to anything else in the loop.


if __name__ == "__main__":
    run_pattern_a_demo()
