"""Shared settings for the COVID-19 X-ray classification project."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "covid_cnn.keras"
METRICS_PATH = REPORTS_DIR / "metrics.json"
HISTORY_PATH = REPORTS_DIR / "history.csv"
CONFUSION_PATH = REPORTS_DIR / "confusion_matrix.csv"
PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
KAGGLE_DATASET = "sid321axn/covid-cxr-image-dataset-research"

# Folder names in the dataset, in label order (0, 1, 2)
CLASS_FOLDERS = ["covid", "normal", "virus"]
# Readable names used in reports and the dashboard
CLASS_NAMES = ["COVID-19", "Normal", "Viral Pneumonia"]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
IMG_SIZE = 192          # images are resized to IMG_SIZE x IMG_SIZE (smaller = faster on CPU)
BATCH_SIZE = 32
MAX_EPOCHS = 30         # early stopping usually ends training earlier
LEARNING_RATE = 1e-3
VAL_SHARE = 0.15        # share of all images used for validation
TEST_SHARE = 0.15       # share of all images used for the final test
SEED = 42

# Name of the last convolutional layer (used for Grad-CAM heatmaps)
LAST_CONV_LAYER = "last_conv"
