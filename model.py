"""
model.py
========
Federated Learning — Diabetic Retinopathy Diagnosis
Author : Major Project Team

Purpose
-------
Defines and exposes the `create_model()` factory function. This module
is the single source of truth for the neural network architecture, ensuring
that both the FL server and all FL clients build *identical* architectures
before exchanging weights.

Architecture
------------
  Backbone  : EfficientNetB0 (pretrained on ImageNet, base frozen)
  Head      : GlobalAveragePooling2D
                → Dense(256, activation='relu')
                → Dropout(0.4)
                → Dense(5, activation='softmax')   # 5 DR grades
  Loss      : sparse_categorical_crossentropy
  Optimizer : Adam (default lr = 1e-3)
  Metric    : accuracy

Usage
-----
  from model import create_model

  model = create_model()
  model.summary()
"""

import logging
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0

# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# Constants (can be overridden via function arguments)
# ──────────────────────────────────────────────────────────────
DEFAULT_IMG_SIZE   = 224   # EfficientNetB0 native input resolution
DEFAULT_NUM_CLASSES = 5    # DR grades: 0 (No DR) → 4 (Proliferative DR)
DROPOUT_RATE       = 0.4
DENSE_UNITS        = 256
LEARNING_RATE      = 1e-3


def create_model(
    num_classes: int = DEFAULT_NUM_CLASSES,
    img_size:    int = DEFAULT_IMG_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> Model:
    """
    Build and compile the EfficientNetB0-based DR classification model.

    The pre-trained EfficientNetB0 backbone is used purely as a frozen
    feature extractor. A small, trainable classification head is appended.
    This design is appropriate for Federated Learning where local datasets
    are small and we only want to communicate the head's gradients.

    Parameters
    ----------
    num_classes : int
        Number of output classes (default = 5 for DR grades 0–4).
    img_size : int
        Spatial dimension of the square input images (default = 224).
    learning_rate : float
        Learning rate for the Adam optimiser (default = 1e-3).

    Returns
    -------
    tf.keras.Model
        A compiled Keras model ready for training or weight exchange.
    """
    logger.info(
        "Building EfficientNetB0 model | input=%dx%d | classes=%d",
        img_size, img_size, num_classes
    )

    # ── 1. Input layer ─────────────────────────────────────────────────────
    inputs = tf.keras.Input(shape=(img_size, img_size, 3), name="input_image")

    # ── 2. EfficientNetB0 backbone (frozen) ────────────────────────────────
    #    include_top=False removes the original 1000-class classification head.
    #    The backbone weights are frozen to act as a fixed feature extractor,
    #    which reduces the number of parameters exchanged in each FL round and
    #    mitigates the risk of catastrophic forgetting on small local datasets.
    backbone = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_tensor=inputs,
    )
    backbone.trainable = False  # Freeze ALL backbone layers
    logger.info("EfficientNetB0 backbone frozen (%d layers)", len(backbone.layers))

    # ── 3. Custom classification head ─────────────────────────────────────
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(backbone.output)
    x = layers.Dense(DENSE_UNITS, activation="relu", name="dense_256")(x)
    x = layers.Dropout(DROPOUT_RATE, name="dropout_04")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    # ── 4. Assemble model ──────────────────────────────────────────────────
    model = Model(inputs=inputs, outputs=outputs, name="DR_EfficientNetB0")

    # ── 5. Compile ─────────────────────────────────────────────────────────
    #    sparse_categorical_crossentropy is used because labels are integers
    #    (0–4), not one-hot encoded vectors.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    trainable_params = sum(
        tf.size(w).numpy() for w in model.trainable_weights
    )
    logger.info(
        "Model compiled | Trainable parameters: %s",
        f"{trainable_params:,}"
    )

    return model


# ──────────────────────────────────────────────────────────────
# Quick sanity check when run directly
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = create_model()
    model.summary()
    logger.info("model.py sanity check passed.")
