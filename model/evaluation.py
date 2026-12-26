"""
Stage 6: Evaluation module for the trained ALL CNN model.
Computes real metrics on unseen test data and saves plots & JSON report to model/results/.
"""

import json
import os
from datetime import datetime

os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".mplconfig")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import Config


def plot_training_curves(history_dict: dict, output_dir: str) -> None:
    """Save accuracy and loss curves from genuine Keras training history."""
    os.makedirs(output_dir, exist_ok=True)
    epochs = range(1, len(history_dict.get("accuracy", [])) + 1)

    # Accuracy graph
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history_dict["accuracy"], "o-", color="#0d6efd", label="Training Accuracy", linewidth=2)
    plt.plot(epochs, history_dict["val_accuracy"], "s-", color="#0d9488", label="Validation Accuracy", linewidth=2)
    plt.title("CNN Training vs Validation Accuracy", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_curve.png"), dpi=140)
    plt.close()

    # Loss graph
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history_dict["loss"], "o-", color="#dc3545", label="Training Loss", linewidth=2)
    plt.plot(epochs, history_dict["val_loss"], "s-", color="#fd7e14", label="Validation Loss", linewidth=2)
    plt.title("CNN Training vs Validation Loss", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=140)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: list, output_path: str) -> None:
    """Save an annotated confusion matrix plot."""
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Unseen Test Set)", fontsize=13, fontweight="bold")
    plt.colorbar(fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=15)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "#0f172a",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def evaluate_model(
    model,
    test_ds,
    history_dict: dict = None,
    output_dir: str = Config.RESULTS_DIR,
    class_names: list = None,
    extra_metadata: dict = None,
) -> dict:
    """Evaluate a trained Keras model on the unseen test dataset and persist results."""
    os.makedirs(output_dir, exist_ok=True)
    if class_names is None:
        class_names = list(Config.CLASS_FOLDERS)  # ["Leukemia", "Normal"]

    y_true = []
    y_probs = []
    for batch_x, batch_y in test_ds:
        preds = model.predict(batch_x, verbose=0).reshape(-1)
        y_probs.extend(preds.tolist())
        y_true.extend(batch_y.numpy().astype(int).reshape(-1).tolist())

    y_true = np.array(y_true, dtype=int)
    y_probs = np.array(y_probs, dtype=float)
    y_pred = (y_probs >= 0.5).astype(int)

    # Metrics treating Leukemia (0) as the positive clinical class of interest
    # and also computing weighted / macro averages for full transparency.
    test_acc = float(accuracy_score(y_true, y_pred))
    precision_leukemia = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    recall_leukemia = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_leukemia = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))

    precision_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report_str = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )

    plot_confusion_matrix(
        cm, class_names, os.path.join(output_dir, "confusion_matrix.png")
    )
    if history_dict:
        plot_training_curves(history_dict, output_dir)

    with open(os.path.join(output_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write("Acute Lymphoblastic Leukemia CNN - Test Set Classification Report\n")
        f.write("=" * 66 + "\n")
        f.write(report_str + "\n")
        f.write(f"Confusion Matrix (rows=true, cols=pred, order={class_names}):\n")
        f.write(str(cm) + "\n")

    final_train_acc = float(history_dict["accuracy"][-1]) if history_dict and history_dict.get("accuracy") else None
    final_val_acc = float(history_dict["val_accuracy"][-1]) if history_dict and history_dict.get("val_accuracy") else None
    final_train_loss = float(history_dict["loss"][-1]) if history_dict and history_dict.get("loss") else None
    final_val_loss = float(history_dict["val_loss"][-1]) if history_dict and history_dict.get("val_loss") else None
    best_val_acc = float(max(history_dict["val_accuracy"])) if history_dict and history_dict.get("val_accuracy") else None

    metrics = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "class_order": class_names,
        "positive_class_note": "Precision, Recall, and F1 reported both for Leukemia class (index 0) and weighted average.",
        "test_samples": int(len(y_true)),
        "test_accuracy": round(test_acc, 4),
        "train_accuracy": round(final_train_acc, 4) if final_train_acc is not None else None,
        "val_accuracy": round(final_val_acc, 4) if final_val_acc is not None else None,
        "best_val_accuracy": round(best_val_acc, 4) if best_val_acc is not None else None,
        "train_loss": round(final_train_loss, 4) if final_train_loss is not None else None,
        "val_loss": round(final_val_loss, 4) if final_val_loss is not None else None,
        "precision": round(precision_leukemia, 4),
        "recall": round(recall_leukemia, 4),
        "f1_score": round(f1_leukemia, 4),
        "precision_weighted": round(precision_weighted, 4),
        "recall_weighted": round(recall_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_str,
        "history": {
            k: [round(float(v), 5) for v in vals]
            for k, vals in (history_dict or {}).items()
            if k in ("accuracy", "val_accuracy", "loss", "val_loss", "lr")
        },
        "metadata": extra_metadata or {},
    }

    with open(os.path.join(output_dir, "evaluation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics
