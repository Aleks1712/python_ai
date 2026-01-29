from pathlib import Path

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "customer_health_profile.csv"
TARGET_COL = "health_risk"
