"""
HELEN Gesture & Sign Language Module
=====================================

A self-contained add-on for the HELEN Unified Sensory Bridge project.

This package does NOT modify or import anything from the existing HELEN
codebase. It only reads camera frames (numpy arrays, e.g. from OpenCV)
and returns plain text results. You wire it into the main system by
calling `HandGestureModule.process_frame(frame)` from wherever HELEN
already has a frame available, and forwarding the returned text into
whatever output channel (speech, display, log) HELEN already uses.

See integration_example.py for a copy-pasteable, non-invasive example.
"""

from .hand_gesture_recognizer import HandGestureModule, GestureResult

__all__ = ["HandGestureModule", "GestureResult"]
