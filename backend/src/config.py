"""
F1-Predict Configuration Module

Defines system-wide constants, file paths, feature definitions, era weighting rules,
cross-validation parameters, and default hyperparameters for XGBoost and LightGBM models.
"""

from pathlib import Path
from typing import Dict, List, Optional

# Directory paths
BACKEND_DIR: Path = Path(__file__).resolve().parent.parent
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2] if (Path(__file__).resolve().parents[2] / "Data").exists() else BACKEND_DIR
DATA_DIR: Path = PROJECT_ROOT / "Data" if (PROJECT_ROOT / "Data").exists() else BACKEND_DIR / "Data"
MODELS_DIR: Path = (
    BACKEND_DIR / "models"
    if (BACKEND_DIR / "models" / "ensemble_model.joblib").exists()
    else (PROJECT_ROOT / "models")
)
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs" if (PROJECT_ROOT / "outputs").exists() else BACKEND_DIR / "outputs"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Data files
RESULTS_CSV: Path = DATA_DIR / "results.csv"
RACES_CSV: Path = DATA_DIR / "races.csv"
CIRCUITS_CSV: Path = DATA_DIR / "circuits.csv"
DRIVERS_CSV: Path = DATA_DIR / "drivers.csv"
CONSTRUCTORS_CSV: Path = DATA_DIR / "constructors.csv"
QUALIFYING_CSV: Path = DATA_DIR / "f1_qualifying_2000_2026.csv"
DRIVER_STANDINGS_CSV: Path = DATA_DIR / "driver_standings.csv"
CONSTRUCTOR_STANDINGS_CSV: Path = DATA_DIR / "constructor_standings.csv"
SEASONS_CSV: Path = DATA_DIR / "seasons.csv"

# Target variable
TARGET_COL: str = "position"

# Identifiers and split parameters
ID_COLS: List[str] = ["season", "round", "driver_id", "constructor_id", "circuit_id"]

# Time-Series Train/Val Cutoff Year
TRAIN_VAL_CUTOFF_YEAR: int = 2023

# Time-Series Cross-Validation: Historical F1 Era Boundaries
# These boundaries define the expanding window splits to match F1's historical eras:
# - Fold 1: Train [1950-1967] → Test [1968-1985] (High mechanical failure era)
# - Fold 2: Train [1950-1985] → Test [1986-2003] (Modern regulations + reliability)
# - Fold 3: Train [1950-2003] → Test [2004-2021] (Hybrid era with perfect reliability)
# Set to None to use automatic equal-sized expanding window splits
CV_ERA_BOUNDARIES: Optional[List[int]] = [1967, 1985, 2003]

# Number of cross-validation folds (only used if CV_ERA_BOUNDARIES is None)
CV_N_SPLITS: int = 3

# Era Weighting Strategy
# Hybrid era (2014-Present): 1.0 weight
# V8 era (2010-2013): 0.8 weight
# Legacy era (pre-2010): 0.5 weight
ERA_WEIGHTS: Dict[str, float] = {
    "hybrid": 1.0,    # 2014+
    "v8": 0.8,        # 2010 - 2013
    "legacy": 0.5,    # < 2010
}

# Categorical Features
CATEGORICAL_FEATURES: List[str] = [
    "driver_id",
    "constructor_id",
    "circuit_id",
]

# Numerical Features
NUMERICAL_FEATURES: List[str] = [
    "grid",
    "driver_rolling_pos_5",
    "driver_rolling_pts_5",
    "constructor_rolling_pos_5",
    "constructor_rolling_pts_5",
    "driver_dnf_rate_10",
    "constructor_dnf_rate_10",
    "circuit_grid_pos_corr",
    "q1_best_gap",  # Sandbagging proxy: Q1 gap to pole time
]

FEATURE_COLS: List[str] = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

# Status phrases considered as mechanical failures for DNF reliability calculation
MECHANICAL_FAILURE_STATUSES: List[str] = [
    "Engine", "Gearbox", "Transmission", "Clutch", "Hydraulics",
    "Electrical", "Suspension", "Brakes", "Differential", "Overheating",
    "Mechanical", "Power Unit", "Turbo", "ERS", "MGU-K", "MGU-H",
    "Oil pressure", "Water pressure", "Fuel pressure", "Wheel nut",
    "Steering", "Radiator", "Puncture", "Driveshaft", "Throttle",
    "Battery", "Exhaust", "Power loss", "Spark plugs"
]

# Default Hyperparameters
XGBOOST_DEFAULT_PARAMS: Dict = {
    "n_estimators": 500,  # Increased from 350
    "max_depth": 6,  # Increased from 5 for more complex patterns
    "learning_rate": 0.025,  # Slightly reduced for more estimators
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.5,  # Increased regularization
    "objective": "reg:absoluteerror",
    "random_state": 42,
    "n_jobs": -1,
}

LIGHTGBM_DEFAULT_PARAMS: Dict = {
    "n_estimators": 500,  # Increased from 350
    "num_leaves": 75,  # Increased from 63 for better outlier capture
    "max_depth": 7,  # Increased from 6
    "learning_rate": 0.025,  # Slightly reduced for more estimators
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.15,  # Increased regularization
    "reg_lambda": 1.5,
    "min_child_samples": 20,  # Add minimum samples per leaf
    "objective": "mae",
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}
