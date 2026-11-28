"""
=============================================================================
test_modules.py - Functional Unit Tests for TC01 to TC13
=============================================================================
Purpose:
  Automated testing suite covering every test case specified in Section 6
  of Lab Assignment 06:
    - TC01: Load face dataset (Images and labels loaded successfully)
    - TC02: Generate positive pairs (Both images belong to same person, label=1)
    - TC03: Generate negative pairs (Images belong to different people, label=0)
    - TC04: Generate feature vectors (128-dimensional vectors produced)
    - TC05: Calculate Euclidean distance (One distance score per image pair)
    - TC06: Train Siamese model (siamese_nn.h5 verified on disk)
    - TC07: Detect a face (Face bounding box generated via Haar Cascade)
    - TC08: Register a new user (Reference representation stored in database)
    - TC09: Recognise registered user (Authenticated with distance < threshold)
    - TC10: Test an unknown user (Unknown user displayed with distance >= threshold)
    - TC11: No face in frame (Zero faces detected message displayed)
    - TC12: Multiple faces in frame (System processes multiple face boxes)
    - TC13: Reject repetitive wall patterns as faces
=============================================================================
"""

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# Ensure local virtual environment packages are found first
_venv_pkgs = os.path.join(PROJECT_ROOT, "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import unittest
import numpy as np
import cv2

import utils
import face_detection
import database
import onboarding
import face_recognition_system

TEST_DB_FILE = os.path.join(CURRENT_DIR, "test_users.db")


class Lab06TestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Prepare temporary test database."""
        if os.path.exists(TEST_DB_FILE):
            os.remove(TEST_DB_FILE)
        database.init_db(TEST_DB_FILE)

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary test database."""
        if os.path.exists(TEST_DB_FILE):
            try:
                os.remove(TEST_DB_FILE)
            except Exception:
                pass

    def test_TC01_load_face_dataset(self):
        """TC01: Dataset loading and preprocessing."""
        (images, labels), _, _, label_map = utils.get_data()
        self.assertGreaterEqual(len(images), 400)
        self.assertEqual(images.shape[1:], (112, 92, 1))
        self.assertEqual(len(label_map), 40)
        print("[PASS] TC01: Dataset loaded successfully (400 images, shape 112x92x1).")

    def test_TC02_generate_positive_pairs(self):
        """TC02: Positive pair generation (Label = 1.0)."""
        (images, labels), _, _, _ = utils.get_data()
        pairs, pair_labels = utils.create_pairs(images, labels)
        pos_indices = np.where(pair_labels == 1.0)[0]
        self.assertGreater(len(pos_indices), 0)
        self.assertEqual(pair_labels[pos_indices[0]], 1.0)
        print(f"[PASS] TC02: Positive pairs generated (Total: {len(pos_indices)}, Label=1.0).")

    def test_TC03_generate_negative_pairs(self):
        """TC03: Negative pair generation (Label = 0.0)."""
        (images, labels), _, _, _ = utils.get_data()
        pairs, pair_labels = utils.create_pairs(images, labels)
        neg_indices = np.where(pair_labels == 0.0)[0]
        self.assertGreater(len(neg_indices), 0)
        self.assertEqual(pair_labels[neg_indices[0]], 0.0)
        print(f"[PASS] TC03: Negative pairs generated (Total: {len(neg_indices)}, Label=0.0).")

    def test_TC04_generate_feature_vectors(self):
        """TC04: 128-dimensional embedding generation."""
        extractor = onboarding.get_feature_extractor()
        dummy_face = np.random.rand(1, 112, 92, 1).astype(np.float32)
        emb = onboarding.extract_embedding(dummy_face, extractor)
        self.assertEqual(emb.shape, (128,))
        print(f"[PASS] TC04: 128-dimensional feature vector produced: {emb.shape}.")

    def test_TC05_calculate_euclidean_distance(self):
        """TC05: Euclidean distance calculation."""
        v1 = np.zeros((128,), dtype=np.float32)
        v2 = np.ones((128,), dtype=np.float32)
        dist = face_recognition_system.calculate_l2_distance(v1, v2)
        expected = np.sqrt(128.0)
        self.assertAlmostEqual(dist, expected, places=3)
        print(f"[PASS] TC05: Euclidean distance verified: {dist:.4f}.")

    def test_TC06_train_siamese_model(self):
        """TC06: Saved Siamese model on disk."""
        model_file = os.path.join(PROJECT_ROOT, "models", "siamese_nn.h5")
        feature_file = os.path.join(PROJECT_ROOT, "models", "feature_extractor.h5")
        self.assertTrue(os.path.exists(model_file))
        self.assertTrue(os.path.exists(feature_file))
        print("[PASS] TC06: Siamese model verified on disk (siamese_nn.h5).")

    def test_TC07_detect_face(self):
        """TC07: Viola-Jones Haar Cascade face detection."""
        detector = face_detection.load_face_detector()
        sample_path = os.path.join(PROJECT_ROOT, "dataset", "att_faces", "s1", "1.pgm")
        img = cv2.imread(sample_path)
        boxes, _ = face_detection.detect_faces(img, detector, scale_factor=1.05, min_neighbors=3, min_size=(30, 30))
        self.assertGreaterEqual(len(boxes), 1)
        print(f"[PASS] TC07: Face bounding box detected: {boxes[0]}.")

    def test_TC08_register_user(self):
        """TC08: User registration and SQLite persistence."""
        u_id = "test_user_01"
        u_name = "Charlie Beginner"
        emb = np.random.rand(128).astype(np.float32)
        database.register_user(u_id, u_name, emb, photo_path=None, db_file=TEST_DB_FILE)
        user = database.get_user(u_id, db_file=TEST_DB_FILE)
        self.assertIsNotNone(user)
        self.assertEqual(user["name"], u_name)
        self.assertEqual(len(user["embedding"]), 128)
        print(f"[PASS] TC08: User '{u_name}' successfully registered in SQLite.")

    def test_TC09_recognise_registered_user(self):
        """TC09: Recognize registered user with distance < threshold."""
        extractor = onboarding.get_feature_extractor()
        ref_tensor = np.ones((1, 112, 92, 1), dtype=np.float32) * 0.4
        ref_emb = onboarding.extract_embedding(ref_tensor, extractor)

        database.register_user("test_user_02", "David Registered", ref_emb, db_file=TEST_DB_FILE)
        users = database.get_all_users(db_file=TEST_DB_FILE)

        # Test with the identical face tensor
        matched, min_dist, _ = face_recognition_system.identify_face(
            ref_tensor, users, extractor, threshold=0.50
        )
        self.assertIsNotNone(matched)
        self.assertEqual(matched["user_id"], "test_user_02")
        print(f"[PASS] TC09: User recognized successfully (Distance: {min_dist:.4f} < Threshold).")

    def test_TC10_test_unknown_user(self):
        """TC10: Reject unknown user when distance >= threshold."""
        extractor = onboarding.get_feature_extractor()
        users = database.get_all_users(db_file=TEST_DB_FILE)
        distant_tensor = np.zeros((1, 112, 92, 1), dtype=np.float32)

        matched, min_dist, _ = face_recognition_system.identify_face(
            distant_tensor, users, extractor, threshold=0.01  # strict threshold
        )
        self.assertIsNone(matched)
        print(f"[PASS] TC10: Unknown user correctly rejected (Distance: {min_dist:.4f} >= Threshold).")

    def test_TC11_no_face_in_frame(self):
        """TC11: Empty/blank frame handling."""
        blank_frame = np.zeros((300, 300, 3), dtype=np.uint8)
        detector = face_detection.load_face_detector()
        boxes, _ = face_detection.detect_faces(blank_frame, detector)
        self.assertEqual(len(boxes), 0)
        print("[PASS] TC11: Zero faces detected on blank frame, handled safely.")

    def test_TC12_multiple_faces_in_frame(self):
        """TC12: Multiple faces in frame handling."""
        detector = face_detection.load_face_detector()
        img1 = cv2.imread(os.path.join(PROJECT_ROOT, "dataset", "att_faces", "s1", "1.pgm"))
        img2 = cv2.imread(os.path.join(PROJECT_ROOT, "dataset", "att_faces", "s2", "1.pgm"))
        dual_img = np.hstack([img1, img2])

        boxes, _ = face_detection.detect_faces(dual_img, detector, scale_factor=1.05, min_neighbors=3, min_size=(30, 30))
        self.assertGreaterEqual(len(boxes), 2)
        print(f"[PASS] TC12: Multiple faces detected and processed: {len(boxes)} faces.")

    def test_TC13_reject_repetitive_pattern_as_face(self):
        """TC13: Repetitive wall-like patterns are not accepted as faces."""
        pattern = np.full((480, 640), 180, dtype=np.uint8)
        step = 48
        for y in range(step // 2, pattern.shape[0], step):
            for x in range(step // 2, pattern.shape[1], step):
                cv2.circle(pattern, (x, y), step // 3, (40,), 2)
                cv2.circle(pattern, (x - step // 9, y - step // 12), step // 18, (220,), -1)
                cv2.circle(pattern, (x + step // 9, y - step // 12), step // 18, (220,), -1)
                cv2.ellipse(pattern, (x, y + step // 10), (step // 8, step // 10),
                            0, 0, 180, (220,), 2)

        detector = face_detection.load_face_detector()
        boxes, _ = face_detection.detect_faces(pattern, detector)
        self.assertEqual(boxes, [])
        print("[PASS] TC13: Repetitive wall-like pattern rejected.")


if __name__ == "__main__":
    print("=" * 65)
    print("  RUNNING FUNCTIONAL TEST SUITE (TC01 - TC13)")
    print("=" * 65)
    unittest.main(verbosity=2)
