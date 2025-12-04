from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
PLOTS_DIR = OUTPUT_DIR / "plots"
TABLES_DIR = OUTPUT_DIR / "tables"

DATA_FILE = DATA_DIR / "Oschadbank_3curr.xlsx"
TARGET_CURRENCY = "USD"

DT = 1.0
ALPHA0 = 0.2
BETA0 = 0.05
LAMBDA = 0.95
Z_THRESHOLD = 3.0
