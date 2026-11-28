"""
=============================================================================
onboarding.py - Multi-Angle User Enrolment & Face Registration Module
=============================================================================
Purpose:
  This module registers a new user by capturing 6 facial images at distinct
  head poses and angles to maximize recognition accuracy and achieve head-pose invariance:
    1. Angle 1/6: Frontal View (Look straight at camera)
    2. Angle 2/6: Turn Head Left (~15 to 20 degrees)
    3. Angle 3/6: Turn Head Right (~15 to 20 degrees)
    4. Angle 4/6: Tilt Head Upward (~15 degrees)
    5. Angle 5/6: Tilt Head Downward (~15 degrees)
    6. Angle 6/6: Frontal View with Smile or Natural Expression

Why 6 Angles Improve Accuracy?
  A single frontal photo fails when a user turns their head even slightly.
  By registering all 6 distinct poses, the Siamese Network stores a 128-d
  representation for each perspective. During live recognition, the system
  compares against all enrolled angles, ensuring reliable authentication
  under natural head movement while firmly rejecting impostors.
=============================================================================
"""

import os
import sys

# Ensure local virtual environment packages are found first
_venv_pkgs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)

import time
import cv2
import numpy as np

try:
    import keras
    from keras.models import load_model
except ImportError:
    import tensorflow as tf
    from tensorflow.keras.models import load_model

from face_detection import load_face_detector, detect_faces, crop_and_preprocess_face
from database import register_user, init_db

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
FEATURE_EXTRACTOR_PATH = os.path.join(MODELS_DIR, "feature_extractor.h5")
MODEL_PATH = os.path.join(MODELS_DIR, "siamese_nn.h5")
REGISTERED_DIR = os.path.join(BASE_DIR, "registered_users")
os.makedirs(REGISTERED_DIR, exist_ok=True)

# 6 Specific Head Angles for Registration
ENROLLMENT_ANGLES = [
    {
        "id": "front",
        "title": "Angle 1/6: Frontal View",
        "instruction": "Look STRAIGHT at the camera",
        "guide": "Center your face and look directly at the lens.",
        "filename": "angle_1_front.png"
    },
    {
        "id": "left",
        "title": "Angle 2/6: Turn Head Left",
        "instruction": "Turn your head slightly to the LEFT (~15 deg)",
        "guide": "Rotate your head slightly to your left side.",
        "filename": "angle_2_left.png"
    },
    {
        "id": "right",
        "title": "Angle 3/6: Turn Head Right",
        "instruction": "Turn your head slightly to the RIGHT (~15 deg)",
        "guide": "Rotate your head slightly to your right side.",
        "filename": "angle_3_right.png"
    },
    {
        "id": "up",
        "title": "Angle 4/6: Tilt Head Up",
        "instruction": "Tilt your head slightly UPWARD (~15 deg)",
        "guide": "Raise your chin slightly while looking toward camera.",
        "filename": "angle_4_up.png"
    },
    {
        "id": "down",
        "title": "Angle 5/6: Tilt Head Down",
        "instruction": "Tilt your head slightly DOWNWARD (~15 deg)",
        "guide": "Lower your chin slightly while keeping eyes visible.",
        "filename": "angle_5_down.png"
    },
    {
        "id": "expression",
        "title": "Angle 6/6: Smile / Natural",
        "instruction": "Face forward with a SMILE or natural expression",
        "guide": "Look straight and smile or show expression.",
        "filename": "angle_6_expression.png"
    }
]

# Cache loaded model in memory
_feature_extractor = None


def get_feature_extractor():
    """Loads and caches the 128-d feature extractor model."""
    global _feature_extractor
    if _feature_extractor is not None:
        return _feature_extractor

    if os.path.exists(FEATURE_EXTRACTOR_PATH):
        try:
            _feature_extractor = load_model(FEATURE_EXTRACTOR_PATH, compile=False)
            return _feature_extractor
        except Exception:
            pass

    if os.path.exists(MODEL_PATH):
        from utils import contrastive_loss, accuracy, euclidean_distance
        full_model = load_model(
            MODEL_PATH,
            custom_objects={
                "contrastive_loss": contrastive_loss,
                "accuracy": accuracy,
                "euclidean_distance": euclidean_distance
            },
            compile=False
        )
        for layer in full_model.layers:
            if "shared_cnn" in layer.name:
                _feature_extractor = layer
                return _feature_extractor
        _feature_extractor = full_model.get_layer("shared_cnn_extractor")
        return _feature_extractor

    raise FileNotFoundError("Model not found! Run 'python siamese_nn.py' first to train the model.")


def extract_embedding(face_tensor, extractor=None):
    """
    Given a preprocessed face tensor of shape (1, 112, 92, 1),
    returns a 128-dimensional NumPy float vector.
    """
    if extractor is None:
        extractor = get_feature_extractor()
    embedding = extractor.predict(face_tensor, verbose=0)
    return embedding.flatten()


def create_montage(crop_images, target_size=(112, 92)):
    """
    Stitches multiple face crops into a single horizontal composite montage.
    """
    crops_resized = [cv2.resize(img, (target_size[1], target_size[0])) for img in crop_images]
    return np.hstack(crops_resized)


def enroll_user_from_images(user_id, name, image_paths, db_file=None):
    """
    Registers a new user from a list of face image files (up to 6 angles).
    """
    detector = load_face_detector()
    extractor = get_feature_extractor()

    embeddings = []
    saved_crops = []
    saved_photo_path = None
    user_folder = os.path.join(REGISTERED_DIR, str(user_id))
    os.makedirs(user_folder, exist_ok=True)

    for i, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None:
            continue
        boxes, _ = detect_faces(img, detector)
        if len(boxes) > 0:
            face_tensor, face_crop = crop_and_preprocess_face(img, boxes[0])
        else:
            face_tensor, face_crop = crop_and_preprocess_face(img, None)

        emb = extract_embedding(face_tensor, extractor)
        embeddings.append(emb)
        saved_crops.append(face_crop)

        # Save individual angle photo
        angle_name = ENROLLMENT_ANGLES[min(i, len(ENROLLMENT_ANGLES)-1)]["filename"]
        cv2.imwrite(os.path.join(user_folder, angle_name), face_crop)

        if saved_photo_path is None:
            saved_photo_path = os.path.join(user_folder, "reference_face.png")
            cv2.imwrite(saved_photo_path, face_crop)

    if not embeddings:
        raise ValueError("Could not find any readable faces in the provided photos.")

    # Save montage if multiple images
    if len(saved_crops) > 1:
        montage = create_montage(saved_crops)
        cv2.imwrite(os.path.join(user_folder, "reference_montage.png"), montage)

    avg_embedding = np.mean(embeddings, axis=0)

    if db_file:
        register_user(user_id, name, avg_embedding, saved_photo_path, angles=embeddings, db_file=db_file)
    else:
        register_user(user_id, name, avg_embedding, saved_photo_path, angles=embeddings)

    print(f"[OK] Successfully enrolled user '{name}' (ID: {user_id}) with {len(embeddings)} angle embedding(s).")
    return True, saved_photo_path


def enroll_user_from_webcam(user_id, name, camera_index=0):
    """
    Registers a new user interactively through webcam by guiding them
    step-by-step through 6 distinct head angles.
    """
    detector = load_face_detector()
    extractor = get_feature_extractor()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[ERROR] Could not open webcam at camera index {camera_index}")
        return False, None

    print(f"\n" + "=" * 65)
    print(f"  MULTI-ANGLE USER ENROLMENT: {name} (ID: {user_id})")
    print(f"=" * 65)
    print("You will capture 6 distinct facial angles for maximum accuracy:")
    for a in ENROLLMENT_ANGLES:
        print(f"  - {a['title']}: {a['instruction']}")
    print("\nInstructions:")
    print("  1. Position your face according to the on-screen instruction.")
    print("  2. Press SPACEBAR to capture each angle.")
    print("  3. Press 'q' to cancel.\n" + "=" * 65 + "\n")

    current_step = 0
    total_steps = len(ENROLLMENT_ANGLES)
    captured_tensors = []
    captured_crops = []

    user_folder = os.path.join(REGISTERED_DIR, str(user_id))
    os.makedirs(user_folder, exist_ok=True)

    feedback_message = ""
    feedback_color = (0, 255, 0)
    feedback_until = 0

    while current_step < total_steps:
        ret, frame = cap.read()
        if not ret:
            break

        boxes, _ = detect_faces(frame, detector)
        display_frame = frame.copy()
        h_frame, w_frame = display_frame.shape[:2]

        step_info = ENROLLMENT_ANGLES[current_step]

        # Top Overlay Banner (Instructions)
        cv2.rectangle(display_frame, (0, 0), (w_frame, 80), (20, 20, 30), cv2.FILLED)
        cv2.putText(display_frame, step_info["title"].upper(), (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.putText(display_frame, f"--> {step_info['instruction']}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Bottom Overlay Banner (Progress & Controls)
        cv2.rectangle(display_frame, (0, h_frame - 55), (w_frame, h_frame), (20, 20, 30), cv2.FILLED)
        controls_text = "Press SPACE to Capture Angle | Press Q to Cancel"
        cv2.putText(display_frame, controls_text, (20, h_frame - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        # Draw Guide Target Box in Center
        target_w, target_h = int(w_frame * 0.40), int(h_frame * 0.55)
        tx1 = (w_frame - target_w) // 2
        ty1 = (h_frame - target_h) // 2 + 15
        cv2.rectangle(display_frame, (tx1, ty1), (tx1 + target_w, ty1 + target_h), (80, 80, 80), 1)

        # Check detected face quality
        face_status = "Waiting for face..."
        box_color = (0, 0, 255)

        if len(boxes) == 0:
            face_status = "No face detected - Center your face in the box"
            box_color = (0, 0, 255)
        elif len(boxes) > 1:
            face_status = "Multiple faces detected - Only 1 person should be in view"
            box_color = (0, 165, 255)
        else:
            bx, by, bw, bh = boxes[0]
            if bw < 70 or bh < 70:
                face_status = "Too far - Move closer to camera for better accuracy"
                box_color = (0, 255, 255)
            else:
                face_status = f"Good Pose! Hold steady and press SPACE"
                box_color = (0, 255, 0)
            cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), box_color, 2)

        # Show face status banner
        cv2.putText(display_frame, face_status, (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

        # Show capture flash confirmation if active
        if time.time() < feedback_until:
            cv2.rectangle(display_frame, (w_frame // 2 - 180, h_frame // 2 - 30),
                          (w_frame // 2 + 180, h_frame // 2 + 30), (0, 200, 0), cv2.FILLED)
            cv2.putText(display_frame, feedback_message, (w_frame // 2 - 160, h_frame // 2 + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        cv2.imshow("Multi-Angle User Enrolment (Press SPACE to Capture, Q to Quit)", display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if len(boxes) == 0:
                print(f"[WARN] No face detected for {step_info['title']}. Please face the camera.")
            elif len(boxes) > 1:
                print(f"[WARN] Multiple faces detected. Ensure only 1 person is present.")
            else:
                bx, by, bw, bh = boxes[0]
                if bw < 70 or bh < 70:
                    print(f"[WARN] Face too small. Move closer to the webcam.")
                else:
                    face_tensor, face_crop = crop_and_preprocess_face(frame, boxes[0])
                    captured_tensors.append(face_tensor)
                    captured_crops.append(face_crop)

                    # Save photo file
                    save_path = os.path.join(user_folder, step_info["filename"])
                    cv2.imwrite(save_path, face_crop)
                    print(f"  [OK] Captured {step_info['title']} ({step_info['instruction']}) -> Saved to {step_info['filename']}")

                    feedback_message = f"CAPTURED {current_step+1}/{total_steps}!"
                    feedback_until = time.time() + 0.6
                    current_step += 1

        elif key == ord('q') or key == 27:
            print("[INFO] Enrolment cancelled by user.")
            cap.release()
            cv2.destroyAllWindows()
            return False, None

    cap.release()
    cv2.destroyAllWindows()

    if len(captured_tensors) < total_steps:
        print("[ERROR] Registration incomplete. Not all 6 angles were captured.")
        return False, None

    # Step 2: Extract 128-d embeddings for each of the 6 angles
    print("\nComputing 128-dimensional embeddings for all 6 angles...")
    embeddings = [extract_embedding(t, extractor) for t in captured_tensors]
    avg_embedding = np.mean(embeddings, axis=0)

    # Save primary reference face (front angle)
    ref_photo_path = os.path.join(user_folder, "reference_face.png")
    cv2.imwrite(ref_photo_path, captured_crops[0])

    # Save 6-angle montage image
    montage_path = os.path.join(user_folder, "reference_montage.png")
    montage_img = create_montage(captured_crops)
    cv2.imwrite(montage_path, montage_img)

    # Register into SQLite database with all 6 angle embeddings
    register_user(user_id, name, avg_embedding, ref_photo_path, angles=embeddings)
    print("\n" + "=" * 65)
    print(f"  [SUCCESS] User '{name}' (ID: {user_id}) enrolled with 6 angle poses!")
    print(f"  Saved reference frontal photo: {ref_photo_path}")
    print(f"  Saved 6-angle montage photo:   {montage_path}")
    print("=" * 65 + "\n")
    return True, ref_photo_path


if __name__ == "__main__":
    init_db()
    if len(sys.argv) >= 3:
        uid = sys.argv[1]
        uname = sys.argv[2]
        enroll_user_from_webcam(uid, uname)
    else:
        print("Usage: python onboarding.py <user_id> <user_name>")
        print("Example: python onboarding.py user_01 Alice")
