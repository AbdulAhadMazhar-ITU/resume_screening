"""Paths and model names shared by training and inference."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
CLASSIFIER_PATH = MODELS_DIR / "classifier.joblib"
META_PATH = MODELS_DIR / "meta.json"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Real dataset (Hugging Face Datasets id)
HF_RESUME_DATASET_ID = "Divyaamith/Kaggle-Resume"
DEFAULT_TARGET_CATEGORY = "INFORMATION-TECHNOLOGY"

MIN_RESUME_CHARS = 40
