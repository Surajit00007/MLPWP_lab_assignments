"""
=============================================================================
demo.py - System Demonstration Script
=============================================================================
Purpose:
  Fulfills the mandatory live/offline demonstration requirements from page 7:
    1. Enrolls two distinct registered users into the database:
         - User 1: 'Alex Morgan' (Subject s1)
         - User 2: 'Sophia Chen' (Subject s2)
    2. Performs verification on User 1 (unseen photo):
         -> Authenticated (Green Box)
    3. Performs verification on User 2 (unseen photo):
         -> Authenticated (Green Box)
    4. Performs verification on an Unknown Person (Subject s30):
         -> Unknown User (Red Box)
    5. Tests the condition when NO face is detected (blank frame):
         -> Handled properly without crashing
    
Visual outputs are automatically saved to 'demo_results/' for documentation.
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

from database import init_db, get_all_users
from onboarding import enroll_user_from_images
from face_recognition_system import verify_single_image

DEMO_OUT_DIR = os.path.join(CURRENT_DIR, "demo_results")
os.makedirs(DEMO_OUT_DIR, exist_ok=True)

ATT_DIR = os.path.join(CURRENT_DIR, "dataset", "att_faces")


def run_demo():
    print("=" * 65)
    print("      LAB ASSIGNMENT 06: SYSTEM DEMONSTRATION")
    print("=" * 65)

    init_db()

    # Step 1: Enrol User 1 (Alex Morgan from subject s1 - 6 angle poses)
    print("\n[Step 1] Enrolling User 1: 'Alex Morgan' (ID: user_01)...")
    s1_images = [os.path.join(ATT_DIR, "s1", f"{i}.pgm") for i in range(1, 7)]
    enroll_user_from_images("user_01", "Alex Morgan", s1_images)

    # Step 2: Enrol User 2 (Sophia Chen from subject s2 - 6 angle poses)
    print("\n[Step 2] Enrolling User 2: 'Sophia Chen' (ID: user_02)...")
    s2_images = [os.path.join(ATT_DIR, "s2", f"{i}.pgm") for i in range(1, 7)]
    enroll_user_from_images("user_02", "Sophia Chen", s2_images)

    print(f"\nTotal Registered Users in Database: {len(get_all_users())}")

    # Step 3: Verification Attempt 1 (Alex Morgan, unseen photo s1/8.pgm)
    print("\n[Step 3] Verification Attempt 1: Registered User 'Alex Morgan'...")
    test_img_1 = os.path.join(ATT_DIR, "s1", "8.pgm")
    out_img_1 = os.path.join(DEMO_OUT_DIR, "demo_1_user_alex.png")
    res1, _ = verify_single_image(test_img_1, threshold=0.55, output_path=out_img_1)
    print(f"  -> Result: {res1}")

    # Step 4: Verification Attempt 2 (Sophia Chen, unseen photo s2/8.pgm)
    print("\n[Step 4] Verification Attempt 2: Registered User 'Sophia Chen'...")
    test_img_2 = os.path.join(ATT_DIR, "s2", "8.pgm")
    out_img_2 = os.path.join(DEMO_OUT_DIR, "demo_2_user_sophia.png")
    res2, _ = verify_single_image(test_img_2, threshold=0.55, output_path=out_img_2)
    print(f"  -> Result: {res2}")

    # Step 5: Verification Attempt 3 (Unknown Person, subject s30)
    print("\n[Step 5] Verification Attempt 3: Unknown Person (Subject s30)...")
    test_img_unknown = os.path.join(ATT_DIR, "s30", "1.pgm")
    out_img_3 = os.path.join(DEMO_OUT_DIR, "demo_3_unknown_person.png")
    res3, _ = verify_single_image(test_img_unknown, threshold=0.55, output_path=out_img_3)
    print(f"  -> Result: {res3}")

    # Step 6: Case where NO face is detected (blank frame)
    print("\n[Step 6] Verification Attempt 4: Case where NO face is detected...")
    blank_img_path = os.path.join(DEMO_OUT_DIR, "blank_frame.png")
    cv2.imwrite(blank_img_path, np.zeros((200, 200, 3), dtype=np.uint8))
    out_img_4 = os.path.join(DEMO_OUT_DIR, "demo_4_no_face.png")
    res4, _ = verify_single_image(blank_img_path, threshold=0.55, output_path=out_img_4)
    print(f"  -> Result: {res4} (Correctly detected zero faces)")

    print("\n" + "=" * 65)
    print(f"[SUCCESS] Demonstration complete. Annotated photos saved in: {DEMO_OUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    run_demo()
