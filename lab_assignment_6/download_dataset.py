"""
Dataset Downloader for AT&T Database of Faces (Lab Assignment 06)
Downloads and extracts images into dataset/att_faces/s1 ... s40
"""

import os
import sys
import zipfile
import urllib.request
import numpy as np

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
ATT_FACES_DIR = os.path.join(DATASET_DIR, "att_faces")

MIRROR_URLS = [
    "https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip",
    "http://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip",
    "https://github.com/milaan9/Clustering-Datasets/raw/master/att_faces.zip",
]

def check_dataset_exists():
    if os.path.exists(ATT_FACES_DIR):
        folders = [d for d in os.listdir(ATT_FACES_DIR) if os.path.isdir(os.path.join(ATT_FACES_DIR, d)) and d.startswith("s")]
        if len(folders) >= 40:
            count = sum(len([f for f in os.listdir(os.path.join(ATT_FACES_DIR, d)) if f.endswith(('.pgm', '.png', '.jpg'))]) for d in folders)
            if count >= 400:
                print(f"[OK] AT&T Dataset already exists with {len(folders)} subjects and {count} images in {ATT_FACES_DIR}")
                return True
    return False

def download_and_extract_zip():
    os.makedirs(DATASET_DIR, exist_ok=True)
    zip_path = os.path.join(DATASET_DIR, "att_faces.zip")

    for url in MIRROR_URLS:
        try:
            print(f"Attempting download from: {url}")
            urllib.request.urlretrieve(url, zip_path)
            if os.path.exists(zip_path) and os.path.getsize(zip_path) > 100000:
                print(f"Downloaded successfully ({os.path.getsize(zip_path)} bytes). Extracting...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(DATASET_DIR)
                
                # Check if extracted directly to DATASET_DIR/att_faces or DATASET_DIR/
                extracted_folders = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]
                if "s1" in extracted_folders and not os.path.exists(ATT_FACES_DIR):
                    os.makedirs(ATT_FACES_DIR, exist_ok=True)
                    for d in extracted_folders:
                        if d.startswith("s"):
                            os.rename(os.path.join(DATASET_DIR, d), os.path.join(ATT_FACES_DIR, d))
                
                if os.path.exists(zip_path):
                    os.remove(zip_path)
                return True
        except Exception as e:
            print(f"Failed to download from {url}: {e}")

    return False

def fallback_via_sklearn():
    print("Falling back to sklearn Olivetti Faces (same 40 subjects x 10 images)...")
    try:
        from sklearn.datasets import fetch_olivetti_faces
        from PIL import Image

        data = fetch_olivetti_faces(shuffle=False)
        images = data.images  # (400, 64, 64)
        targets = data.target

        os.makedirs(ATT_FACES_DIR, exist_ok=True)
        for i, (img, target) in enumerate(zip(images, targets)):
            subject_folder = os.path.join(ATT_FACES_DIR, f"s{target + 1}")
            os.makedirs(subject_folder, exist_ok=True)
            
            # Convert float [0, 1] to uint8 [0, 255] and resize to 92x112 (W x H)
            img_uint8 = (img * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_uint8).resize((92, 112), Image.Resampling.BILINEAR)
            
            img_idx = (i % 10) + 1
            pil_img.save(os.path.join(subject_folder, f"{img_idx}.png"))
        
        print(f"[OK] Successfully populated {ATT_FACES_DIR} with 40 subjects (10 images each) via Olivetti faces.")
        return True
    except Exception as e:
        print(f"Fallback via sklearn failed: {e}")
        return False

def main():
    if check_dataset_exists():
        return
    if download_and_extract_zip():
        if check_dataset_exists():
            return
    if fallback_via_sklearn():
        if check_dataset_exists():
            return
    print("[ERROR] Could not obtain the AT&T Faces dataset automatically.")
    sys.exit(1)

if __name__ == "__main__":
    main()
