"""
eval_threshold.py
Calculates distance distributions between genuine and impostor pairs on the test dataset
to find the optimal decision threshold.
"""

import os
import sys
import numpy as np

_venv_pkgs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import get_data, create_pairs
from onboarding import get_feature_extractor, extract_embedding
from face_recognition_system import calculate_l2_distance

def evaluate():
    extractor = get_feature_extractor()
    _, _, (x_test, y_test), _ = get_data()
    test_pairs, test_labels = create_pairs(x_test, y_test)

    pos_dists = []
    neg_dists = []

    for pair, label in zip(test_pairs[:100], test_labels[:100]):
        emb_a = extract_embedding(np.expand_dims(pair[0], axis=0), extractor)
        emb_b = extract_embedding(np.expand_dims(pair[1], axis=0), extractor)
        d = calculate_l2_distance(emb_a, emb_b)
        if label == 1.0:
            pos_dists.append(d)
        else:
            neg_dists.append(d)

    print(f"Positive pairs mean distance: {np.mean(pos_dists):.4f} (std: {np.std(pos_dists):.4f}, min: {np.min(pos_dists):.4f}, max: {np.max(pos_dists):.4f})")
    print(f"Negative pairs mean distance: {np.mean(neg_dists):.4f} (std: {np.std(neg_dists):.4f}, min: {np.min(neg_dists):.4f}, max: {np.max(neg_dists):.4f})")

    # Optimal threshold is roughly midpoint between means
    opt_thresh = (np.mean(pos_dists) + np.mean(neg_dists)) / 2.0
    print(f"Recommended Decision Threshold: {opt_thresh:.4f}")

if __name__ == "__main__":
    evaluate()
