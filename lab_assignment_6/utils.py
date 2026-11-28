"""
=============================================================================
utils.py - Dataset Preprocessing & Siamese Helper Functions
=============================================================================
Purpose:
  This module provides all utility functions for Lab Assignment 06:
    1. Image loading and grayscale normalization (112 height x 92 width x 1 channel)
    2. Positive & Negative pair generation for training the Siamese Network
    3. Construction of the shared Convolutional Neural Network (CNN)
    4. Euclidean distance calculation between two 128-d feature vectors
    5. Contrastive Loss function and custom binary accuracy metric
=============================================================================
"""

import os
import sys

# Ensure local virtual environment packages are found first
_venv_pkgs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)

import random
import cv2
import numpy as np

# Use Keras / TensorFlow tensor operations
try:
    import keras
    import keras.ops as ops
    from keras.models import Sequential, Model
    from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Lambda
except ImportError:
    import tensorflow as tf
    ops = tf.math
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Lambda

# Dimensions defined by project requirements (Height=112, Width=92, Grayscale=1)
IMG_HEIGHT = 112
IMG_WIDTH = 92
IMG_CHANNELS = 1


def load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH)):
    """
    Step 1: Read an image from disk in grayscale mode and resize to (112, 92).
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image file from: {image_path}")
    
    # Note: cv2.resize takes (width, height)
    if img.shape[0] != target_size[0] or img.shape[1] != target_size[1]:
        img = cv2.resize(img, (target_size[1], target_size[0]))
    return img


def img_to_array(img):
    """
    Step 2: Normalize pixel values from [0, 255] to [0.0, 1.0] and add channel dimension.
    Shape becomes: (112, 92, 1)
    """
    arr = np.array(img, dtype=np.float32) / 255.0
    if len(arr.shape) == 2:
        arr = np.expand_dims(arr, axis=-1)
    return arr


def get_data(dataset_dir="dataset/att_faces"):
    """
    Loads all 40 subjects from the AT&T Database of Faces (10 images each = 400 images).
    Splits into 8 images per subject for training (320 images) and 2 for testing (80 images).
    
    Returns:
      (images, labels): Complete dataset arrays
      (x_train, y_train): Training split
      (x_test, y_test): Testing split
      label_mapping: Dictionary mapping folder name ('s1'..'s40') to integer id (0..39)
    """
    if not os.path.isabs(dataset_dir):
        dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), dataset_dir)

    # Sort subject folders: 's1', 's2', ..., 's40'
    subject_folders = sorted(
        [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d)) and d.startswith("s")],
        key=lambda x: int(x[1:]) if x[1:].isdigit() else x
    )

    if not subject_folders:
        raise FileNotFoundError(f"No subject folders ('s1'..'s40') found in {dataset_dir}. Run download_dataset.py first.")

    images = []
    labels = []
    label_mapping = {}

    for label_idx, folder_name in enumerate(subject_folders):
        label_mapping[folder_name] = label_idx
        folder_path = os.path.join(dataset_dir, folder_name)
        img_files = sorted([f for f in os.listdir(folder_path) if f.endswith(('.pgm', '.png', '.jpg', '.jpeg'))])
        
        for img_file in img_files:
            file_path = os.path.join(folder_path, img_file)
            img = load_img(file_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
            arr = img_to_array(img)
            images.append(arr)
            labels.append(label_idx)

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)

    # 8 images per subject for train, 2 for test
    x_train, y_train, x_test, y_test = [], [], [], []
    for subject_id in range(len(subject_folders)):
        indices = np.where(labels == subject_id)[0]
        x_train.extend(images[indices[:8]])
        y_train.extend(labels[indices[:8]])
        x_test.extend(images[indices[8:]])
        y_test.extend(labels[indices[8:]])

    x_train = np.array(x_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int32)
    x_test = np.array(x_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int32)

    return (images, labels), (x_train, y_train), (x_test, y_test), label_mapping


def create_pairs(x, y):
    """
    Generates balanced positive and negative image pairs for Siamese training.
      - Positive Pair: Two different images of the SAME person  -> Label = 1.0
      - Negative Pair: Two images of DIFFERENT people           -> Label = 0.0
    
    Returns:
      pairs: Array of shape (N, 2, 112, 92, 1)
      labels: Array of shape (N,) containing 1.0 or 0.0
    """
    pairs = []
    pair_labels = []

    unique_classes = np.unique(y)
    class_indices = [np.where(y == c)[0] for c in unique_classes]
    num_classes = len(unique_classes)

    for c in range(num_classes):
        indices = class_indices[c]
        num_images = len(indices)
        for i in range(num_images):
            # 1. Positive Pair: Same person (different photo)
            pos_idx = (i + 1) % num_images
            pairs.append([x[indices[i]], x[indices[pos_idx]]])
            pair_labels.append(1.0)

            # 2. Negative Pair: Different person (randomly chosen)
            other_c = (c + random.randint(1, num_classes - 1)) % num_classes
            neg_idx = random.randint(0, len(class_indices[other_c]) - 1)
            pairs.append([x[indices[i]], x[class_indices[other_c]][neg_idx]])
            pair_labels.append(0.0)

    pairs = np.array(pairs, dtype=np.float32)
    pair_labels = np.array(pair_labels, dtype=np.float32)

    # Shuffle pairs so positive and negative examples are interleaved
    shuffle_order = np.arange(len(pair_labels))
    np.random.seed(42)
    np.random.shuffle(shuffle_order)
    return pairs[shuffle_order], pair_labels[shuffle_order]


def create_shared_network(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)):
    """
    Task 3: Shared CNN Feature Extractor
    Takes an input face of (112, 92, 1) and converts it into a 128-dimensional vector.
    Architecture:
      1. Conv2D (64 filters, 3x3, ReLU)
      2. MaxPooling2D (2x2 pool)
      3. Conv2D (64 filters, 3x3, ReLU)
      4. Flatten
      5. Dense (128 neurons, Sigmoid activation)
    """
    model = Sequential([
        Input(shape=input_shape),
        Conv2D(64, (3, 3), activation='relu', name='conv1'),
        MaxPooling2D(pool_size=(2, 2), name='maxpool1'),
        Conv2D(64, (3, 3), activation='relu', name='conv2'),
        Flatten(name='flatten'),
        Dense(128, activation='sigmoid', name='embedding_128')
    ], name='shared_cnn_extractor')
    return model


def euclidean_distance(vects):
    """
    Calculates Euclidean distance between two feature vectors:
      D(x1, x2) = sqrt( sum( (x1 - x2)^2 ) )
    """
    x, y = vects
    sum_square = ops.sum(ops.square(x - y), axis=1, keepdims=True)
    return ops.sqrt(ops.maximum(sum_square, 1e-7))


def eucl_dist_output_shape(shapes):
    """Specifies the output shape of the Lambda distance layer: (batch_size, 1)."""
    return (shapes[0][0], 1)


def contrastive_loss(y_true, y_pred, margin=1.0):
    """
    Task 5: Contrastive Loss Function
    Learns to pull matching face pairs together (small distance)
    and push non-matching face pairs apart by at least 'margin' (e.g. 1.0).
    
    Formula:
      Loss = y_true * (D)^2 + (1 - y_true) * max(margin - D, 0)^2
    """
    y_true = ops.cast(y_true, dtype=y_pred.dtype)
    square_pred = ops.square(y_pred)
    margin_square = ops.square(ops.maximum(margin - y_pred, 0.0))
    return ops.mean(y_true * square_pred + (1.0 - y_true) * margin_square)


def accuracy(y_true, y_pred):
    """
    Custom Verification Accuracy:
    Classifies a pair as MATCH (1) if distance < 0.5, else NON-MATCH (0).
    """
    y_true = ops.cast(y_true, dtype=y_pred.dtype)
    pred_labels = ops.cast(y_pred < 0.5, dtype=y_true.dtype)
    return ops.mean(ops.cast(ops.equal(y_true, pred_labels), dtype=y_true.dtype))


if __name__ == "__main__":
    print("[INFO] Testing utils module...")
    (full_imgs, full_lbls), (x_tr, y_tr), (x_te, y_te), _ = get_data()
    print(f"[OK] Dataset loaded: {len(full_imgs)} images, shape: {full_imgs.shape[1:]}")
    tr_pairs, tr_lbls = create_pairs(x_tr, y_tr)
    print(f"[OK] Created {len(tr_pairs)} balanced training pairs.")
    shared_net = create_shared_network()
    print(f"[OK] Shared CNN created. Output vector length: {shared_net.output_shape[-1]}")
