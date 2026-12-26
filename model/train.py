"""
Stage 6: Train the CNN model on the patient-independent C-NMC 2019 dataset.
Run with: python -m model.train
"""

import json
import os
import time

# Ensure writable cache directories in restricted environments
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("KERAS_HOME", os.path.join(BASE_DIR, ".keras"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(BASE_DIR, ".mplconfig"))

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from config import Config
from model.cnn_model import build_cnn_model
from model.evaluation import evaluate_model


def load_datasets():
    """Load train, validation, and test datasets with identical [0, 1] normalization."""
    img_size = (Config.IMG_HEIGHT, Config.IMG_WIDTH)
    batch_size = Config.BATCH_SIZE

    train_raw = tf.keras.utils.image_dataset_from_directory(
        Config.TRAIN_DIR,
        labels="inferred",
        label_mode="binary",
        class_names=Config.CLASS_FOLDERS,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        Config.VAL_DIR,
        labels="inferred",
        label_mode="binary",
        class_names=Config.CLASS_FOLDERS,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        Config.TEST_DIR,
        labels="inferred",
        label_mode="binary",
        class_names=Config.CLASS_FOLDERS,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    norm_layer = tf.keras.layers.Rescaling(1.0 / 255.0)
    autotune = tf.data.AUTOTUNE

    train_ds = train_raw.map(lambda x, y: (norm_layer(x), y), num_parallel_calls=autotune).cache().prefetch(autotune)
    val_ds = val_raw.map(lambda x, y: (norm_layer(x), y), num_parallel_calls=autotune).cache().prefetch(autotune)
    test_ds = test_raw.map(lambda x, y: (norm_layer(x), y), num_parallel_calls=autotune).cache().prefetch(autotune)

    return train_ds, val_ds, test_ds, train_raw.class_names


def compute_class_weights(train_dir: str) -> dict:
    """Compute balanced class weights to handle class imbalance in C-NMC 2019."""
    counts = {}
    for idx, cls_name in enumerate(Config.CLASS_FOLDERS):
        cls_dir = os.path.join(train_dir, cls_name)
        n = len([f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        counts[idx] = n
    total = sum(counts.values())
    weights = {idx: total / (2.0 * max(count, 1)) for idx, count in counts.items()}
    print(f"Training class counts: {counts} | Class weights: { {k: round(v, 3) for k, v in weights.items()} }")
    return weights, counts


def main():
    start = time.time()
    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)

    print("=== Stage 6: Training ALL Detection CNN ===")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Devices: {tf.config.list_physical_devices()}")

    train_ds, val_ds, test_ds, class_names = load_datasets()
    print(f"Class order (Keras binary labels): {class_names} (0={class_names[0]}, 1={class_names[1]})")
    class_weights, train_counts = compute_class_weights(Config.TRAIN_DIR)

    # Set seeds for reproducibility
    tf.random.set_seed(42)
    np.random.seed(42)

    model = build_cnn_model(
        input_shape=(Config.IMG_HEIGHT, Config.IMG_WIDTH, Config.IMG_CHANNELS),
        learning_rate=Config.LEARNING_RATE,
        use_augmentation=True,
    )
    model.summary()

    # CPU-friendly epoch cap (overridable via env var)
    epochs = int(os.environ.get("ALL_TRAIN_EPOCHS", "10"))

    # Workaround for Keras 2.13 bug where ModelCheckpoint passes unsupported `options`
    # kwarg to native .keras format saver.
    class SafeBestModelCheckpoint(tf.keras.callbacks.Callback):
        def __init__(self, filepath, monitor="val_loss"):
            super().__init__()
            self.filepath = filepath
            self.monitor = monitor
            self.best = float("inf")

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            current = logs.get(self.monitor)
            if current is not None and current < self.best:
                print(
                    f"\nEpoch {epoch + 1}: {self.monitor} improved from {self.best:.5f} to {current:.5f}, "
                    f"saving model to {self.filepath}"
                )
                self.best = float(current)
                self.model.save(self.filepath)

    callbacks = [
        SafeBestModelCheckpoint(filepath=Config.MODEL_PATH, monitor="val_loss"),
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print(f"\nStarting training for up to {epochs} epochs (image={Config.IMG_HEIGHT}x{Config.IMG_WIDTH}, batch={Config.BATCH_SIZE})...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # Ensure best checkpoint is saved & reloaded for unbiased test evaluation
    if not os.path.exists(Config.MODEL_PATH):
        model.save(Config.MODEL_PATH)

    best_model = tf.keras.models.load_model(Config.MODEL_PATH)

    elapsed = round(time.time() - start, 1)
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    metrics = evaluate_model(
        best_model,
        test_ds,
        history_dict=history_dict,
        output_dir=Config.RESULTS_DIR,
        class_names=class_names,
        extra_metadata={
            "training_seconds": elapsed,
            "epochs_completed": len(history_dict.get("loss", [])),
            "epochs_requested": epochs,
            "image_size": [Config.IMG_HEIGHT, Config.IMG_WIDTH],
            "batch_size": Config.BATCH_SIZE,
            "train_class_counts": train_counts,
            "device": "CPU" if not tf.config.list_physical_devices("GPU") else "GPU",
            "note": "Model trained and evaluated strictly on genuine C-NMC 2019 images with patient-level separation (no leakage).",
        },
    )

    print("\n=== Training & Evaluation Complete ===")
    print(f"Elapsed time: {elapsed}s")
    print(f"Model saved to: {Config.MODEL_PATH}")
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Precision (Leukemia): {metrics['precision']:.4f} | Weighted: {metrics['precision_weighted']:.4f}")
    print(f"Recall (Leukemia):    {metrics['recall']:.4f} | Weighted: {metrics['recall_weighted']:.4f}")
    print(f"F1-Score (Leukemia):  {metrics['f1_score']:.4f} | Weighted: {metrics['f1_weighted']:.4f}")
    print("\n" + metrics["classification_report"])


if __name__ == "__main__":
    main()
