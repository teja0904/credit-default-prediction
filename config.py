from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"

RANDOM_STATE = 42
N_FOLDS = 5
TARGET = "default"
