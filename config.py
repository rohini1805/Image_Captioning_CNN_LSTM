from pathlib import Path


# =========================
# PROJECT PATHS
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
CAPTION_FILE = DATA_DIR / "captions.txt"

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# =========================
# MODEL FILES
# =========================

MODEL_FILE = MODEL_DIR / "caption_model.keras"
TOKENIZER_FILE = MODEL_DIR / "tokenizer.pkl"
FEATURE_FILE = MODEL_DIR / "image_features.pkl"
HISTORY_FILE = OUTPUT_DIR / "training_history.pkl"


# =========================
# IMAGE SETTINGS
# =========================

IMAGE_SIZE = (224, 224)


# =========================
# MODEL SETTINGS
# =========================

EMBEDDING_DIM = 256
LSTM_UNITS = 256

MAX_VOCAB_SIZE = 10000
MAX_SEQUENCE_LENGTH = 40


# =========================
# TRAINING SETTINGS
# =========================

BATCH_SIZE = 32
EPOCHS = 20

RANDOM_SEED = 42

VALIDATION_SPLIT = 0.10
TEST_SPLIT = 0.10


# =========================
# SPECIAL TOKENS
# =========================

START_TOKEN = "<start>"
END_TOKEN = "<end>"