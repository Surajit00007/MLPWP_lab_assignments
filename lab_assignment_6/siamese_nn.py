"""
=============================================================================
siamese_nn.py - Siamese Neural Network Construction & Training Pipeline
=============================================================================
Purpose:
  This script builds, trains, and saves the Siamese Neural Network:
    1. Loads the AT&T Faces dataset (40 subjects, 400 photos).
    2. Creates pairs of images (positive pairs with label 1, negative with label 0).
    3. Builds the shared CNN and connects two inputs via Euclidean distance layer.
    4. Compiles with Adam optimizer and Contrastive Loss (margin=1.0).
    5. Trains for 15 epochs and saves:
         - 'models/siamese_nn.h5' (Full Siamese Network)
         - 'models/feature_extractor.h5' (128-d Feature Extractor)
         - 'models/training_history.png' (Loss and accuracy plots)
=============================================================================
"""

import os
import sys

# Ensure local virtual environment packages are found first
_venv_pkgs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)

import matplotlib
matplotlib.use('Agg')  # Headless mode for saving plots to disk
import matplotlib.pyplot as plt
import numpy as np

try:
    import keras
    from keras.models import Model
    from keras.layers import Input, Lambda
    from keras.optimizers import Adam
except ImportError:
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Lambda
    from tensorflow.keras.optimizers import Adam

from utils import (
    IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS,
    get_data, create_pairs, create_shared_network,
    euclidean_distance, eucl_dist_output_shape,
    contrastive_loss, accuracy
)

# Output directory for saved models and plots
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "siamese_nn.h5")
FEATURE_EXTRACTOR_PATH = os.path.join(MODELS_DIR, "feature_extractor.h5")
HISTORY_PLOT_PATH = os.path.join(MODELS_DIR, "training_history.png")


def build_siamese_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)):
    """
    Task 4: Construct the Siamese Neural Network
    - Left input and Right input (both shape: 112x92x1)
    - Pass both through the SAME shared CNN extractor (shared weights)
    - Lambda layer calculates the Euclidean distance between both 128-d outputs
    """
    input_left = Input(shape=input_shape, name="left_image_input")
    input_right = Input(shape=input_shape, name="right_image_input")

    # Shared feature extractor CNN
    shared_cnn = create_shared_network(input_shape)

    # Extract 128-d feature embeddings
    feature_left = shared_cnn(input_left)
    feature_right = shared_cnn(input_right)

    # Compute Euclidean distance: D = ||f(x1) - f(x2)||
    distance_output = Lambda(
        euclidean_distance,
        output_shape=eucl_dist_output_shape,
        name="euclidean_distance_layer"
    )([feature_left, feature_right])

    siamese_network = Model(
        inputs=[input_left, input_right],
        outputs=distance_output,
        name="siamese_face_verifier"
    )
    return siamese_network, shared_cnn


def train_siamese_network(epochs=15, batch_size=128, margin=1.0, learning_rate=0.001):
    """
    Task 5: Complete Training Pipeline
    """
    print("=" * 65)
    print("  SIAMESE NEURAL NETWORK TRAINING PIPELINE")
    print("=" * 65)

    # Step 1: Load and split the AT&T Dataset
    print("\n[Step 1] Loading AT&T Face Dataset...")
    (full_imgs, full_lbls), (x_train, y_train), (x_test, y_test), label_mapping = get_data()
    print(f"  Total images loaded: {len(full_imgs)} across {len(label_mapping)} subjects.")
    print(f"  Training set: {len(x_train)} images | Testing set: {len(x_test)} images.")

    # Step 2: Generate pairs
    print("\n[Step 2] Generating Positive and Negative Image Pairs...")
    train_pairs, train_labels = create_pairs(x_train, y_train)
    test_pairs, test_labels = create_pairs(x_test, y_test)
    print(f"  Training pairs: {len(train_pairs)} (Positive: {np.sum(train_labels == 1)}, Negative: {np.sum(train_labels == 0)})")
    print(f"  Testing pairs:  {len(test_pairs)} (Positive: {np.sum(test_labels == 1)}, Negative: {np.sum(test_labels == 0)})")

    # Step 3: Construct model
    print("\n[Step 3] Constructing Siamese Neural Network Architecture...")
    siamese_model, shared_cnn = build_siamese_model()
    siamese_model.summary()

    # Step 4: Compile model with Contrastive Loss
    print("\n[Step 4] Compiling Model with Adam & Contrastive Loss...")
    def loss_function(y_true, y_pred):
        return contrastive_loss(y_true, y_pred, margin=margin)

    siamese_model.compile(
        loss=loss_function,
        optimizer=Adam(learning_rate=learning_rate),
        metrics=[accuracy]
    )

    # Step 5: Train
    print(f"\n[Step 5] Training Model ({epochs} Epochs, Batch Size {batch_size})...")
    history = siamese_model.fit(
        [train_pairs[:, 0], train_pairs[:, 1]],
        train_labels,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=([test_pairs[:, 0], test_pairs[:, 1]], test_labels),
        verbose=1
    )

    # Step 6: Save Models
    print(f"\n[Step 6] Saving Trained Weights to: {MODELS_DIR}...")
    siamese_model.save(MODEL_PATH)
    shared_cnn.save(FEATURE_EXTRACTOR_PATH)
    print(f"  [OK] Saved full model: {MODEL_PATH}")
    print(f"  [OK] Saved feature extractor: {FEATURE_EXTRACTOR_PATH}")

    # Step 7: Plot Training History
    print("\n[Step 7] Generating Training History Curves...")
    plt.figure(figsize=(12, 5))

    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss', marker='o')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Val Loss', marker='s')
    plt.title('Contrastive Loss vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='Val Accuracy', marker='s')
    plt.title('Verification Accuracy vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(HISTORY_PLOT_PATH, dpi=300)
    plt.close()
    print(f"  [OK] Saved loss/accuracy curves to: {HISTORY_PLOT_PATH}")

    # Evaluate on test pairs
    eval_res = siamese_model.evaluate([test_pairs[:, 0], test_pairs[:, 1]], test_labels, verbose=0)
    print(f"\nFinal Test Loss: {eval_res[0]:.4f} | Final Test Accuracy: {eval_res[1] * 100:.2f}%")
    print("=" * 65)
    return siamese_model, shared_cnn, history


if __name__ == "__main__":
    train_siamese_network(epochs=15, batch_size=128)
