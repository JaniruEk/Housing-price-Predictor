from pathlib import Path

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent

# Data and model directories
DATA_DIR = BASE_DIR
MODELS_DIR = BASE_DIR / "models"

# Ensure model directory exists when module is imported
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# File locations
DATA_FILE = DATA_DIR / "Housing.csv"
MODEL_FILE = MODELS_DIR / "house_model.pkl"
SCALER_FILE = MODELS_DIR / "scaler.pkl"
FEATURE_FILE = MODELS_DIR / "features.pkl"
CLUSTER_FILE = MODELS_DIR / "clusterer.pkl"
CLUSTERED_CSV = MODELS_DIR / "clustered.csv"
