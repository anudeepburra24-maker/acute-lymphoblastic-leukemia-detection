"""
Stage 7: Prediction system for the trained ALL CNN model.
Loads the model once into memory and runs real inference on uploaded images.
"""

import os
import threading

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("KERAS_HOME", os.path.join(BASE_DIR, ".keras"))

import tensorflow as tf

from config import Config
from model.cnn_model import preprocess_image_for_prediction


class LeukemiaPredictor:
    """Thread-safe singleton-style predictor wrapping the trained Keras CNN."""

    def __init__(self, model_path: str = Config.MODEL_PATH):
        self.model_path = model_path
        self._model = None
        self._lock = threading.Lock()

    def is_model_available(self) -> bool:
        return os.path.isfile(self.model_path)

    def load_model(self):
        with self._lock:
            if self._model is None:
                if not os.path.isfile(self.model_path):
                    raise FileNotFoundError(
                        f"Trained model not found at {self.model_path}. Run `python -m model.train` first."
                    )
                self._model = tf.keras.models.load_model(self.model_path, compile=False)
        return self._model

    def predict(self, image_source) -> dict:
        """
        Run real CNN inference on an image file path, bytes, or file stream.
        Model output p = P(Normal Cell). Therefore P(Leukemia-Affected Cell) = 1 - p.
        """
        model = self.load_model()
        batch = preprocess_image_for_prediction(
            image_source, target_size=(Config.IMG_HEIGHT, Config.IMG_WIDTH)
        )
        prob_normal = float(model.predict(batch, verbose=0)[0][0])
        prob_normal = min(max(prob_normal, 0.0), 1.0)
        prob_leukemia = 1.0 - prob_normal

        if prob_normal >= 0.5:
            predicted_index = 1
            confidence = prob_normal
        else:
            predicted_index = 0
            confidence = prob_leukemia

        return {
            "class_index": predicted_index,
            "class_short": Config.CLASS_SHORT[predicted_index],
            "predicted_class": Config.CLASS_LABELS[predicted_index],
            "confidence": round(confidence * 100.0, 2),
            "prob_normal": round(prob_normal * 100.0, 2),
            "prob_leukemia": round(prob_leukemia * 100.0, 2),
        }


# Shared instance reused across all Flask requests
predictor = LeukemiaPredictor()
