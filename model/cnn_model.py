"""
Stage 4 & 5: Image preprocessing utilities and CNN architecture for
binary classification of Acute Lymphoblastic Leukemia (ALL) vs Normal blood cells.
"""

import io
import os
from typing import Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

from config import Config


def validate_and_load_image(image_source) -> Image.Image:
    """
    Validate and load an image from a file path, bytes, or file-like object.
    Converts cleanly to RGB and raises ValueError for invalid/corrupted inputs.
    """
    try:
        if isinstance(image_source, (bytes, bytearray)):
            stream = io.BytesIO(image_source)
            img = Image.open(stream)
        elif hasattr(image_source, "read"):
            img = Image.open(image_source)
        elif isinstance(image_source, str):
            if not os.path.isfile(image_source):
                raise ValueError(f"Image file not found: {image_source}")
            img = Image.open(image_source)
        else:
            raise ValueError("Unsupported image input type.")

        # Verify image integrity before loading pixels
        img.load()
        if img.width < 16 or img.height < 16:
            raise ValueError("Image dimensions are too small (minimum 16x16 pixels).")
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def preprocess_pil_image(
    img: Image.Image,
    target_size: Tuple[int, int] = (Config.IMG_HEIGHT, Config.IMG_WIDTH),
) -> np.ndarray:
    """
    Identical preprocessing used during training and prediction:
    1. Convert to RGB
    2. Resize to target_size (width, height) using bilinear interpolation
    3. Convert to float32 and normalize pixels to [0, 1]
    4. Return array with shape (height, width, 3)
    """
    rgb = img.convert("RGB")
    resized = rgb.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr


def preprocess_image_for_prediction(
    image_source,
    target_size: Tuple[int, int] = (Config.IMG_HEIGHT, Config.IMG_WIDTH),
) -> np.ndarray:
    """Validate, preprocess, and add batch dimension -> shape (1, H, W, 3)."""
    img = validate_and_load_image(image_source)
    arr = preprocess_pil_image(img, target_size=target_size)
    return np.expand_dims(arr, axis=0)


def build_data_augmentation() -> tf.keras.Sequential:
    """Data augmentation applied ONLY during training (not validation/test/inference)."""
    return models.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.12),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )


def build_cnn_model(
    input_shape: Tuple[int, int, int] = (
        Config.IMG_HEIGHT,
        Config.IMG_WIDTH,
        Config.IMG_CHANNELS,
    ),
    learning_rate: float = Config.LEARNING_RATE,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """
    Build a modular CNN for binary blood cell classification:
    Output sigmoid probability corresponds to class 1 ('Normal'),
    so P(Leukemia) = 1.0 - P(Normal).
    """
    inputs = layers.Input(shape=input_shape, name="input_image")
    x = inputs

    if use_augmentation:
        x = build_data_augmentation()(x)

    # Conv Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("relu", name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.15, name="drop1")(x)

    # Conv Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("relu", name="relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.20, name="drop2")(x)

    # Conv Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Activation("relu", name="relu3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.25, name="drop3")(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(128, use_bias=False, name="dense1")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Activation("relu", name="relu_dense")(x)
    x = layers.Dropout(0.40, name="drop_dense")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output_sigmoid")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ALL_Leukemia_CNN")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
