"""
=============================================================================
face_recognition_system.py - Real-Time Face Verification & Authentication
=============================================================================
Purpose:
  This module performs face recognition on live webcam video or static photos:
    1. Detects face(s) using OpenCV Haar Cascade.
    2. Crops and normalizes the face to (112, 92, 1).
    3. Passes face through the trained shared CNN to extract a 128-d vector.
    4. Compares Euclidean distance (L2 norm) against all registered users:
         Distance = sqrt( sum( (live_emb - registered_emb)^2 ) )
    5. Authentication Decision:
         - If minimum distance < Threshold (e.g. 0.60):
             AUTHENTICATED -> Green bounding box with user's name
         - If minimum distance >= Threshold:
             UNKNOWN USER   -> Red bounding box with 'Unknown User'
=============================================================================
"""

import os
import sys

# Ensure local virtual environment packages are found first
_venv_pkgs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)

import cv2
import numpy as np

from face_detection import load_face_detector, detect_faces, crop_and_preprocess_face, draw_face_box
from onboarding import get_feature_extractor, extract_embedding
from database import get_all_users

# Decision threshold: distances below this indicate a verified match
DEFAULT_THRESHOLD = 0.60


def calculate_l2_distance(emb1, emb2):
    """
    Computes standard Euclidean distance (L2 norm) between two embedding vectors.
    """
    diff = emb1.flatten() - emb2.flatten()
    return float(np.sqrt(np.dot(diff, diff)))


def identify_face(face_tensor, registered_users, feature_extractor, threshold=DEFAULT_THRESHOLD):
    """
    Compares a live face tensor against all registered users in the database.
    Leverages multi-angle embeddings (6 poses) for high pose-invariant accuracy.
    
    Returns:
      matched_user (dict or None): User dictionary if authenticated, else None.
      min_distance (float): Smallest Euclidean distance found.
      all_distances (list): List of tuples: [(user_id, name, distance), ...]
    """
    if not registered_users:
        return None, 999.0, []

    # Step 1: Extract 128-d embedding for the live face
    live_embedding = extract_embedding(face_tensor, feature_extractor)

    # Step 2: Compare against every registered user across all enrolled angles
    distance_list = []
    for user in registered_users:
        if "angles" in user and len(user["angles"]) > 0:
            # Multi-angle matching: finds the closest enrolled pose
            angle_dists = [calculate_l2_distance(live_embedding, a_emb) for a_emb in user["angles"]]
            min_angle_dist = min(angle_dists)
            centroid_dist = calculate_l2_distance(live_embedding, user["embedding"])
            # Blend: primary weight on best matching angle, soft weight on centroid
            best_dist = float(0.85 * min_angle_dist + 0.15 * centroid_dist)
        else:
            # Single-embedding fallback
            best_dist = calculate_l2_distance(live_embedding, user["embedding"])

        distance_list.append((user["user_id"], user["name"], best_dist, user))

    # Sort from smallest to largest distance
    distance_list.sort(key=lambda item: item[2])
    best_id, best_name, min_distance, best_user = distance_list[0]

    all_scores = [(d[0], d[1], d[2]) for d in distance_list]

    # Step 3: Apply threshold
    if min_distance < threshold:
        return best_user, min_distance, all_scores
    else:
        return None, min_distance, all_scores


def verify_single_image(image_path, threshold=DEFAULT_THRESHOLD, output_path=None):
    """
    Verifies a face in a static image file (useful for grading and demonstrations).
    """
    detector = load_face_detector()
    extractor = get_feature_extractor()
    users = get_all_users()

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read test image: {image_path}")

    # Detect blank/uniform frame
    if np.sum(img) == 0 or np.std(img) < 5:
        print("[INFO] No face detected (blank image).")
        return [], img

    boxes, _ = detect_faces(img, detector, scale_factor=1.05, min_neighbors=3, min_size=(30, 30))
    results = []

    # If static portrait, evaluate full image as face ROI
    if len(boxes) == 0:
        boxes = [(0, 0, img.shape[1], img.shape[0])]

    display_img = img.copy()
    for bbox in boxes:
        face_tensor, _ = crop_and_preprocess_face(img, bbox)
        matched_user, min_dist, _ = identify_face(face_tensor, users, extractor, threshold)

        if matched_user is not None:
            label = f"{matched_user['name']}"
            color = (0, 255, 0)  # Green for Match
            results.append({"status": "authenticated", "user": matched_user["name"], "distance": min_dist})
        else:
            label = "Unknown User"
            color = (0, 0, 255)  # Red for Unknown
            results.append({"status": "unknown", "user": "Unknown", "distance": min_dist})

        draw_face_box(display_img, bbox, label=label, score=min_dist, color=color)

    if output_path:
        cv2.imwrite(output_path, display_img)

    return results, display_img


def run_realtime_recognition(camera_index=0, threshold=DEFAULT_THRESHOLD):
    """
    Runs real-time face recognition loop using the webcam.
    Press 'q' or 'ESC' to exit.
    """
    detector = load_face_detector()
    extractor = get_feature_extractor()
    users = get_all_users()

    print("\n=======================================================")
    print("  REAL-TIME FACE RECOGNITION (Press 'q' to exit)")
    print("=======================================================")
    print(f"  Enrolled Users in DB: {len(users)}")
    print(f"  Recognition Threshold: {threshold:.2f}")
    print("=======================================================\n")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[ERROR] Could not open webcam at camera index {camera_index}")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes, _ = detect_faces(frame, detector)
        display_frame = frame.copy()

        # Status text
        status_text = f"Enrolled: {len(users)} | Threshold: {threshold:.2f} | Faces: {len(boxes)}"
        cv2.putText(display_frame, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        if len(boxes) == 0:
            cv2.putText(display_frame, "No face detected", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        for bbox in boxes:
            face_tensor, _ = crop_and_preprocess_face(frame, bbox)
            matched_user, min_dist, _ = identify_face(face_tensor, users, extractor, threshold)

            if matched_user is not None:
                label = f"{matched_user['name']}"
                color = (0, 255, 0)
            else:
                label = "Unknown User"
                color = (0, 0, 255)

            draw_face_box(display_frame, bbox, label=label, score=min_dist, color=color)

        cv2.imshow("Face Recognition (Press Q to Quit)", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Real-time face recognition closed.")


if __name__ == "__main__":
    t = float(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_THRESHOLD
    run_realtime_recognition(threshold=t)
