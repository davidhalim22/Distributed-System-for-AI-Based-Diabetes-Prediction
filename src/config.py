"""Project-wide paths and experiment settings."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- data
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATASET_PATH = PROCESSED_DATA_DIR / "merged_GSE41762_GSE76894.csv"
SPLITS_DIR = PROCESSED_DATA_DIR / "splits" / DATASET_PATH.stem

# ------------------------------------------------------------- results
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
MODELS_DIR = RESULTS_DIR / "models" / DATASET_PATH.stem
RUNS_DIR = RESULTS_DIR / "runs"                  # NEW: one folder per experiment run
STABILITY_DIR = RESULTS_DIR / "stability"        # NEW: AI analysis outputs
BIOLOGY_DIR = RESULTS_DIR / "biology"            # NEW: Computational Biology outputs
DISTRIBUTED_DIR = RESULTS_DIR / "distributed"    # NEW: Distributed Systems outputs

# ------------------------------------------------------ dataset columns
TARGET_COLUMN = "Diabetes_Status"
ID_COLUMN = "Sample_ID"
CSV_INDEX_COLUMN = "Unnamed: 0"

# ------------------------------------------------ machine-learning setup
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

# ------------------------------------------- NEW: stability experiment
DEFAULT_RUN_ID = f"stability_{DATASET_PATH.stem}"
MODEL_NAMES = ("Logistic Regression", "Random Forest", "XGBoost")
LOGISTIC_C = 0.1              # fixed value from the initial model-tuning run
N_ITERATIONS = 50             # random train/test splits per model
TOP_N_GENES = 20              # genes kept per model and iteration
CONSISTENCY_THRESHOLD = 0.5   # gene must be in the top-N in >= 50% of iterations, for every model


for _directory in (
    PROCESSED_DATA_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR,
    RUNS_DIR, STABILITY_DIR, BIOLOGY_DIR, DISTRIBUTED_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)
