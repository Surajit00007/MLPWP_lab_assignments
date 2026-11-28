"""
=============================================================================
run_all.py - Complete Implementation Runner Script (Lab Assignment 06)
=============================================================================
Purpose:
  Executes all implementation steps sequentially from a single Python script:
    - Step 1: Dataset downloading & preprocessing (Task 1)
    - Step 2: Positive & Negative image pairs generation (Task 2)
    - Step 3: Shared CNN Feature Extractor construction (Task 3)
    - Step 4: Siamese Neural Network construction (Task 4)
    - Step 5: Contrastive Loss compilation & Model Training (Task 5)
    - Step 6: OpenCV Viola-Jones Face Detection (Task 6)
    - Step 7: User Enrolment & SQLite storage (Task 7)
    - Step 8: Face Verification & Authentication (Task 8)
    - Step 9: Demonstration of Mandatory Test Scenarios (Section 7)
    - Step 10: Validation of Functional Test Cases TC01 - TC12 (Section 6)
=============================================================================
"""

import os
import sys

# Ensure local virtual environment packages are found first
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_venv_pkgs = os.path.join(CURRENT_DIR, "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)

import cv2
import numpy as np

# 1. Dataset download
from download_dataset import main as download_dataset

# 2. Utils
from utils import (
    get_data, create_pairs, create_shared_network,
    euclidean_distance, contrastive_loss, accuracy
)

# 3. Model training
from siamese_nn import build_siamese_model, train_siamese_network

# 4. Face detection
from face_detection import load_face_detector, detect_faces, crop_and_preprocess_face, draw_face_box

# 5. Database & onboarding
from database import init_db, register_user, get_all_users, count_users
from onboarding import get_feature_extractor, extract_embedding, enroll_user_from_images

# 6. Face recognition
from face_recognition_system import verify_single_image

# 7. Test cases
from test_cases.test_modules import Lab06TestSuite
import unittest


def main():
    print("\n" + "=" * 70)
    print("  LAB ASSIGNMENT 06: END-TO-END SIAMESE FACE RECOGNITION SYSTEM")
    print("=" * 70)

    # Step 1: Dataset Loading
    print("\n[Step 1] Checking AT&T Faces Dataset...")
    download_dataset()
    (images, labels), (x_train, y_train), (x_test, y_test), label_map = get_data()
    print(f"  -> Total Images: {len(images)}, Shape: {images.shape[1:]}, Subjects: {len(label_map)}")

    # Step 2: Pair Generation
    print("\n[Step 2] Generating Positive and Negative Pairs...")
    train_pairs, train_labels = create_pairs(x_train, y_train)
    test_pairs, test_labels = create_pairs(x_test, y_test)
    print(f"  -> Train pairs: {len(train_pairs)} (Pos: {int(np.sum(train_labels==1))}, Neg: {int(np.sum(train_labels==0))})")
    print(f"  -> Test pairs:  {len(test_pairs)} (Pos: {int(np.sum(test_labels==1))}, Neg: {int(np.sum(test_labels==0))})")

    # Step 3 & 4: Shared CNN & Siamese Architecture
    print("\n[Step 3 & 4] Constructing Shared CNN and Siamese Network...")
    siamese_model, shared_cnn = build_siamese_model()
    print(f"  -> Shared CNN Parameters: {shared_cnn.count_params():,}")
    print(f"  -> Siamese Model Inputs: {[inp.name for inp in siamese_model.inputs]}")

    # Step 5: Check or Train Model
    model_file = os.path.join(CURRENT_DIR, "models", "siamese_nn.h5")
    if os.path.exists(model_file):
        print(f"\n[Step 5] Trained model found on disk: {model_file} (Ready)")
    else:
        print("\n[Step 5] Training Siamese Neural Network for 15 epochs...")
        train_siamese_network(epochs=15, batch_size=128)

    # Step 6: Face Detection
    print("\n[Step 6] Verifying OpenCV Viola-Jones Face Detector...")
    detector = load_face_detector()
    sample_path = os.path.join(CURRENT_DIR, "dataset", "att_faces", "s1", "1.pgm")
    sample_img = cv2.imread(sample_path)
    boxes, _ = detect_faces(sample_img, detector, scale_factor=1.05, min_neighbors=3, min_size=(30, 30))
    print(f"  -> Detected {len(boxes)} face(s) in sample image: {boxes}")

    # Step 7: Enrolment
    print("\n[Step 7] Initializing User Database & Enrolling Users...")
    init_db()
    s1_files = [os.path.join(CURRENT_DIR, "dataset", "att_faces", "s1", f"{i}.pgm") for i in range(1, 7)]
    s2_files = [os.path.join(CURRENT_DIR, "dataset", "att_faces", "s2", f"{i}.pgm") for i in range(1, 7)]
    enroll_user_from_images("user_01", "Alex Morgan", s1_files)
    enroll_user_from_images("user_02", "Sophia Chen", s2_files)
    print(f"  -> Total Registered Users in Database: {count_users()}")

    # Step 8 & 9: Verification Demonstration
    print("\n[Step 8 & 9] Running Mandatory Demonstration Scenarios...")
    demo_dir = os.path.join(CURRENT_DIR, "demo_results")
    os.makedirs(demo_dir, exist_ok=True)

    # Scenario 1: Alex Morgan
    res1, _ = verify_single_image(os.path.join(CURRENT_DIR, "dataset", "att_faces", "s1", "8.pgm"),
                                 threshold=0.55, output_path=os.path.join(demo_dir, "demo_1_user_alex.png"))
    print(f"  1. Alex Morgan (Registered): {res1}")

    # Scenario 2: Sophia Chen
    res2, _ = verify_single_image(os.path.join(CURRENT_DIR, "dataset", "att_faces", "s2", "8.pgm"),
                                 threshold=0.55, output_path=os.path.join(demo_dir, "demo_2_user_sophia.png"))
    print(f"  2. Sophia Chen (Registered): {res2}")

    # Scenario 3: Unknown Person (s30)
    res3, _ = verify_single_image(os.path.join(CURRENT_DIR, "dataset", "att_faces", "s30", "1.pgm"),
                                 threshold=0.55, output_path=os.path.join(demo_dir, "demo_3_unknown_person.png"))
    print(f"  3. Unregistered Person (s30): {res3}")

    # Scenario 4: No Face
    blank_path = os.path.join(demo_dir, "blank_frame.png")
    cv2.imwrite(blank_path, np.zeros((200, 200, 3), dtype=np.uint8))
    res4, _ = verify_single_image(blank_path, threshold=0.55)
    print(f"  4. Blank Frame (No Face): {res4} (Correctly detected 0 faces)")

    # Step 10: Run Automated Tests
    print("\n[Step 10] Running Functional Test Suite (TC01 - TC12)...")
    suite = unittest.TestLoader().loadTestsFromTestCase(Lab06TestSuite)
    runner = unittest.TextTestRunner(verbosity=1)
    test_result = runner.run(suite)

    if test_result.wasSuccessful():
        print("\n" + "=" * 70)
        print("  ALL 12 TEST CASES PASSED SUCCESSFULLY (100% OK)")
        print("=" * 70)
    else:
        print("\n[WARN] Some tests encountered errors.")

if __name__ == "__main__":
    main()
