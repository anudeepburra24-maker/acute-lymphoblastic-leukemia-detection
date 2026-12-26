import os
import secrets


class Config:
    """Application configuration for the ALL CNN detection web app."""

    BASE_DIR = os.path.abspath(os.path.dirname(__file__))

    # Security
    SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("FLASK_ENV") == "production"

    # Paths
    DATASET_DIR = os.path.join(BASE_DIR, "dataset")
    TRAIN_DIR = os.path.join(DATASET_DIR, "train")
    VAL_DIR = os.path.join(DATASET_DIR, "validation")
    TEST_DIR = os.path.join(DATASET_DIR, "test")
    DATASET_SUMMARY_PATH = os.path.join(BASE_DIR, "dataset_summary.json")

    MODEL_DIR = os.path.join(BASE_DIR, "model")
    MODEL_PATH = os.path.join(MODEL_DIR, "leukemia_cnn.keras")
    RESULTS_DIR = os.path.join(MODEL_DIR, "results")
    METRICS_PATH = os.path.join(RESULTS_DIR, "evaluation_metrics.json")

    DATA_DIR = os.path.join(BASE_DIR, "data")
    DATABASE_PATH = os.path.join(DATA_DIR, "app.db")
    # Private upload folder (served only via authenticated Flask route)
    UPLOAD_FOLDER = os.path.join(DATA_DIR, "uploads")
    IMAGES_DIR = os.path.join(BASE_DIR, "static", "images")

    # Upload validation
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB max upload size

    # Model hyperparameters (CPU-friendly)
    IMG_HEIGHT = 128
    IMG_WIDTH = 128
    IMG_CHANNELS = 3
    BATCH_SIZE = 32
    EPOCHS = 20
    LEARNING_RATE = 0.001

    # Class folders (alphabetical order in Keras image_dataset_from_directory):
    # 0 -> Leukemia (all / cancer), 1 -> Normal (hem / healthy)
    CLASS_FOLDERS = ["Leukemia", "Normal"]
    CLASS_LABELS = {
        0: "Leukemia-Affected Cell",
        1: "Normal Cell",
    }
    CLASS_SHORT = {
        0: "Leukemia",
        1: "Normal",
    }
