"""
=============================================================================
face_detection.py - Face Detection using OpenCV (Viola-Jones Method)
=============================================================================
Purpose:
  This module detects faces in webcam frames or images using OpenCV's
  pre-trained Haar Cascade Classifier ('haarcascade_frontalface_default.xml').
  
How it works:
  1. Input frame is converted to grayscale.
  2. detectMultiScale() scans the frame and finds bounding boxes around faces: (x, y, w, h).
  3. The detected face region is cropped, resized to (112, 92), normalized to [0, 1],
     and converted into a 4D tensor ready for the neural network.
=============================================================================
"""

import os
import sys

# Ensure local virtual environment packages are found first
_venv_pkgs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)

import cv2

# Safeguard against incompatible cv2 versions missing CascadeClassifier
if not hasattr(cv2, "CascadeClassifier"):
    if _venv_pkgs not in sys.path:
        sys.path.insert(0, _venv_pkgs)
    for mod in list(sys.modules.keys()):
        if mod == 'cv2' or mod.startswith('cv2.'):
            del sys.modules[mod]
    import cv2

import numpy as np

# Model input dimensions (Height=112, Width=92)
FACE_HEIGHT = 112
FACE_WIDTH = 92


def get_cascade_path():
    """Locates the pre-installed Haar Cascade XML file from OpenCV."""
    cascade_filename = "haarcascade_frontalface_default.xml"
    if hasattr(cv2, 'data') and hasattr(cv2.data, 'haarcascades'):
        standard_path = os.path.join(cv2.data.haarcascades, cascade_filename)
        if os.path.exists(standard_path):
            return standard_path

    local_path = os.path.join(os.path.dirname(__file__), cascade_filename)
    if os.path.exists(local_path):
        return local_path

    return cascade_filename


def load_face_detector():
    """Loads and returns the Haar Cascade face detector classifier."""
    cascade_path = get_cascade_path()
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar Cascade XML from: {cascade_path}")
    return detector


def detect_faces(frame, detector=None, scale_factor=1.1, min_neighbors=5, min_size=(40, 40)):
    """
    Detects faces in an RGB/BGR or grayscale frame.
    
    Returns:
      bboxes: A list of bounding boxes [(x, y, w, h), ...]
      gray_frame: Grayscale version of the frame
    """
    if detector is None:
        detector = load_face_detector()

    # Step 1: Convert frame to grayscale for face detection
    if len(frame.shape) == 3:
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray_frame = frame

    # Step 2: Detect faces using Viola-Jones multi-scale search
    detected = detector.detectMultiScale(
        gray_frame,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    if isinstance(detected, tuple):
        bboxes = []
    elif isinstance(detected, np.ndarray):
        bboxes = detected.tolist()
    else:
        bboxes = list(detected)

    return bboxes, gray_frame


def crop_and_preprocess_face(frame, bbox=None, target_size=(FACE_HEIGHT, FACE_WIDTH)):
    """
    Crops the detected face, resizes to (112, 92), normalizes pixels to [0, 1],
    and expands dimensions to (1, 112, 92, 1) for the Siamese neural network.
    
    Returns:
      face_tensor: Float32 array of shape (1, 112, 92, 1) normalized in [0, 1]
      face_crop: Grayscale uint8 image of shape (112, 92) for display
    """
    target_h, target_w = target_size

    if bbox is not None:
        x, y, w, h = bbox
        # If the detected box covers nearly the whole frame, use the full image
        if w >= 0.75 * frame.shape[1] and h >= 0.75 * frame.shape[0]:
            face_roi = frame
        else:
            # Expand margin around face to include forehead and chin
            margin_x = int(0.15 * w)
            margin_y = int(0.20 * h)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(frame.shape[1], x + w + margin_x)
            y2 = min(frame.shape[0], y + h + margin_y)
            face_roi = frame[y1:y2, x1:x2]
    else:
        face_roi = frame

    # Convert cropped face to grayscale
    if len(face_roi.shape) == 3:
        face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    else:
        face_gray = face_roi

    # Resize to target dimensions (width=92, height=112)
    face_resized = cv2.resize(face_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Normalize pixels to range [0.0, 1.0] and add batch & channel dimensions
    face_normalized = face_resized.astype(np.float32) / 255.0
    face_tensor = np.expand_dims(np.expand_dims(face_normalized, axis=-1), axis=0)

    return face_tensor, face_resized


def draw_face_box(frame, bbox, label="Face", score=None, color=(0, 255, 0), thickness=2):
    """
    Draws a bounding box and a label banner above the face on the image frame.
    Green (0, 255, 0) = Recognized
    Red (0, 0, 255)   = Unknown User
    """
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

    text = label
    if score is not None:
        text = f"{label} (d={score:.2f})"

    # Background label banner
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y_text = max(y - 8, th + 8)
    cv2.rectangle(frame, (x, y_text - th - 4), (x + tw + 4, y_text + baseline - 2), color, cv2.FILLED)
    cv2.putText(frame, text, (x + 2, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame


if __name__ == "__main__":
    print("[INFO] Initializing Haar Cascade Face Detector...")
    detector = load_face_detector()
    print("[OK] Face detector ready.")
