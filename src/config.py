from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
APP_DIR = PROJECT_ROOT / "app"
DB_PATH = DATA_DIR / "demand_forecasting.db"

DEFAULT_DATA_PATH = RAW_DATA_DIR / "air_passengers.csv"
DEFAULT_DATE_COL = "date"
DEFAULT_TARGET_COL = "passengers"
DEFAULT_TEST_SIZE = 24
DEFAULT_SEQUENCE_LENGTH = 12
