"""
F1-Predict: Complete Model Training Pipeline

This script orchestrates the end-to-end training process:
1. Data Preprocessing & Cleaning
2. Feature Engineering (Rolling Statistics, Momentum, Reliability)
3. Chronological Train/Test Split (< 2023 vs >= 2023)
4. Era-Based Sample Weighting
5. Dual-Branch Ensemble Training (XGBoost + LightGBM)
6. Model Evaluation & Validation
7. Artifact Serialization

Usage:
    python train.py
    python train.py --cutoff-year 2023 --verbose
    python train.py --output-dir ./custom_models
"""

import argparse
import sys
from pathlib import Path
import warnings
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

# Add backend to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    DATA_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    TRAIN_VAL_CUTOFF_YEAR,
    FEATURE_COLS,
    TARGET_COL,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    ERA_WEIGHTS,
    CV_ERA_BOUNDARIES,
    CV_N_SPLITS
)
from src.preprocessing.cleaner import DataPreprocessor
from src.features.pipeline import FeaturePipeline
from src.features.encoders import build_preprocessor
from src.models.validation import create_chronological_split, generate_era_weights
from src.models.ensemble import F1EnsembleRegressor
from src.models.xgboost_branch import build_xgboost_model
from src.models.lightgbm_branch import build_lightgbm_model
from src.models.cross_validation import ensemble_cross_validate


warnings.filterwarnings('ignore', category=UserWarning)


def print_section(title: str, char: str = "=", width: int = 80) -> None:
    """Print a formatted section header."""
    print("\n" + char * width)
    print(title.center(width))
    print(char * width + "\n")


def load_and_preprocess_data(data_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """
    Load and preprocess raw F1 data.
    
    Args:
        data_dir: Directory containing raw CSV files
        verbose: Print progress messages
        
    Returns:
        Preprocessed DataFrame
    """
    if verbose:
        print_section("STEP 1: DATA LOADING & PREPROCESSING")
    
    # Load raw CSV files
    results_path = data_dir / "results.csv"
    races_path = data_dir / "races.csv"
    drivers_path = data_dir / "drivers.csv"
    circuits_path = data_dir / "circuits.csv"
    
    if verbose:
        print("Loading raw CSV files...")
    
    results = pd.read_csv(results_path)
    races = pd.read_csv(races_path)
    drivers = pd.read_csv(drivers_path)
    circuits = pd.read_csv(circuits_path) if circuits_path.exists() else None
    
    if verbose:
        print(f"  ✓ Results: {len(results):,} records")
        print(f"  ✓ Races: {len(races):,} races")
        print(f"  ✓ Drivers: {len(drivers):,} drivers")
        if circuits is not None:
            print(f"  ✓ Circuits: {len(circuits):,} circuits")
    
    # Run preprocessing pipeline
    if verbose:
        print("\nRunning data preprocessing pipeline...")
    
    preprocessor = DataPreprocessor(verbose=verbose)
    df_clean = preprocessor.preprocess(results, races, drivers, circuits)
    
    if verbose:
        print(f"\n✓ Preprocessing complete: {len(df_clean):,} clean records")
        print(f"  Date range: {df_clean['date'].min()} → {df_clean['date'].max()}")
        print(f"  Season range: {df_clean['season'].min()} → {df_clean['season'].max()}")
    
    return df_clean


def engineer_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Engineer rolling statistics and momentum features.
    
    Args:
        df: Preprocessed DataFrame
        verbose: Print progress messages
        
    Returns:
        DataFrame with engineered features
    """
    if verbose:
        print_section("STEP 2: FEATURE ENGINEERING")
    
    feature_pipeline = FeaturePipeline()
    df_featured = feature_pipeline.fit_transform(df)
    
    if verbose:
        print(f"✓ Feature engineering complete")
        print(f"  Total features: {len(df_featured.columns)}")
        print(f"  Model features: {len(FEATURE_COLS)}")
        print(f"    Categorical: {len(CATEGORICAL_FEATURES)}")
        print(f"    Numerical: {len(NUMERICAL_FEATURES)}")
    
    return df_featured


def create_train_test_split(
    df: pd.DataFrame,
    cutoff_year: int,
    verbose: bool = True
) -> tuple:
    """
    Create chronological train/test split.
    
    Args:
        df: Featured DataFrame
        cutoff_year: Year to split on (train < cutoff, test >= cutoff)
        verbose: Print progress messages
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, train_df, test_df, train_seasons)
    """
    if verbose:
        print_section("STEP 3: CHRONOLOGICAL TRAIN/TEST SPLIT")
        print(f"Cutoff Year: {cutoff_year}")
        print(f"  Training: Seasons < {cutoff_year}")
        print(f"  Testing: Seasons >= {cutoff_year}\n")
    
    # Create chronological split
    train_df, test_df = create_chronological_split(df, cutoff_year=cutoff_year)
    
    # Extract features and target
    X_train = train_df[FEATURE_COLS].copy()
    y_train = train_df[TARGET_COL].values
    train_seasons = train_df["season"].values
    
    X_test = test_df[FEATURE_COLS].copy()
    y_test = test_df[TARGET_COL].values
    
    if verbose:
        print(f"Training Set:")
        print(f"  Samples: {len(train_df):,}")
        print(f"  Seasons: {train_df['season'].min()} - {train_df['season'].max()}")
        print(f"  Races: {train_df.groupby(['season', 'round']).ngroups}")
        
        print(f"\nTest Set:")
        print(f"  Samples: {len(test_df):,}")
        print(f"  Seasons: {test_df['season'].min()} - {test_df['season'].max()}")
        print(f"  Races: {test_df.groupby(['season', 'round']).ngroups}")
    
    return X_train, X_test, y_train, y_test, train_df, test_df, train_seasons


def compute_era_weights(
    train_seasons: np.ndarray,
    era_weights: dict = ERA_WEIGHTS,
    verbose: bool = True
) -> np.ndarray:
    """
    Compute era-based sample weights.
    
    Args:
        train_seasons: Array of season years
        era_weights: Dictionary of era weight configurations
        verbose: Print progress messages
        
    Returns:
        Array of sample weights
    """
    if verbose:
        print_section("STEP 4: ERA-BASED SAMPLE WEIGHTING")
    
    sample_weights = generate_era_weights(pd.Series(train_seasons), era_weights)
    
    if verbose:
        hybrid_count = np.sum(train_seasons >= 2014)
        v8_count = np.sum((train_seasons >= 2010) & (train_seasons < 2014))
        legacy_count = np.sum(train_seasons < 2010)
        
        print(f"Era Weight Configuration:")
        print(f"  Hybrid Era (2014+): weight={era_weights['hybrid']:.1f} → {hybrid_count:,} samples")
        print(f"  V8 Era (2010-2013): weight={era_weights['v8']:.1f} → {v8_count:,} samples")
        print(f"  Legacy Era (<2010): weight={era_weights['legacy']:.1f} → {legacy_count:,} samples")
        
        print(f"\nRationale: Modern F1 has near-perfect reliability (~5% DNF rate).")
        print(f"Legacy era had 40%+ mechanical failure rates. Weighting prevents")
        print(f"the model from overestimating DNF risk in contemporary races.")
    
    return sample_weights


def build_and_fit_preprocessor(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    verbose: bool = True
) -> tuple:
    """
    Build and fit the feature preprocessor (encoder + scaler).
    
    Args:
        X_train: Training features
        X_test: Test features
        verbose: Print progress messages
        
    Returns:
        Tuple of (preprocessor, X_train_transformed, X_test_transformed)
    """
    if verbose:
        print_section("STEP 5: FEATURE PREPROCESSING")
        print("Building ColumnTransformer:")
        print(f"  Categorical: Ordinal Encoding + Imputation")
        print(f"  Numerical: StandardScaler + Imputation\n")
    
    preprocessor = build_preprocessor(CATEGORICAL_FEATURES, NUMERICAL_FEATURES)
    
    if verbose:
        print("Fitting preprocessor on training data...")
    
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    
    if verbose:
        print(f"✓ Preprocessor fitted")
        print(f"  Training shape: {X_train_transformed.shape}")
        print(f"  Test shape: {X_test_transformed.shape}")
    
    return preprocessor, X_train_transformed, X_test_transformed


def train_ensemble_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
    train_seasons: np.ndarray = None,
    enable_cv: bool = True,
    n_cv_splits: int = 3,
    era_boundaries: list = None,
    verbose: bool = True
) -> tuple:
    """
    Train the dual-branch ensemble (XGBoost + LightGBM) with optional cross-validation.
    
    Args:
        X_train: Transformed training features
        y_train: Training target
        sample_weights: Era-based sample weights
        train_seasons: Season array for cross-validation
        enable_cv: Whether to perform cross-validation
        n_cv_splits: Number of CV folds (if era_boundaries not provided)
        era_boundaries: Optional manual F1 era boundaries (e.g., [1967, 1985, 2003])
        verbose: Print progress messages
        
    Returns:
        Tuple of (trained ensemble model, cv_results or None)
    """
    if verbose:
        print_section("STEP 6: DUAL-BRANCH ENSEMBLE TRAINING")
        print("Architecture: XGBoost (Branch A) + LightGBM (Branch B)")
        print("\nBranch A: XGBoost")
        print("  - Level-wise tree growth")
        print("  - Objective: reg:absoluteerror (MAE)")
        print("  - Strength: Captures core pace hierarchy")
        
        print("\nBranch B: LightGBM")
        print("  - Leaf-wise tree growth")
        print("  - Objective: mae")
        print("  - num_leaves: 63 (increased for edge case detection)")
        print("  - Strength: Identifies subtle edge cases & outliers")
    
    # Perform cross-validation if requested
    cv_results = None
    if enable_cv and train_seasons is not None:
        if verbose:
            if era_boundaries:
                print(f"\nPerforming expanding window CV with F1 era boundaries: {era_boundaries}")
            else:
                print(f"\nPerforming expanding window CV with {n_cv_splits} automatic splits...")
        
        # Create ensemble for CV
        cv_ensemble = F1EnsembleRegressor()
        cv_results = ensemble_cross_validate(
            ensemble_model=cv_ensemble,
            X=X_train,
            y=y_train,
            seasons=train_seasons,
            sample_weights=sample_weights,
            n_splits=n_cv_splits,
            era_boundaries=era_boundaries,
            verbose=verbose
        )
    
    if verbose:
        print("\nTraining final ensemble on full training set...\n")
    
    # Train final ensemble on full training data
    ensemble = F1EnsembleRegressor()
    ensemble.fit(X_train, y_train, sample_weight=sample_weights)
    
    if verbose:
        print("✓ Ensemble training complete")
    
    return ensemble, cv_results


def evaluate_model(
    ensemble: F1EnsembleRegressor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_df: pd.DataFrame,
    verbose: bool = True
) -> dict:
    """
    Evaluate model performance on test set.
    
    Args:
        ensemble: Trained ensemble model
        X_test: Transformed test features
        y_test: Test target
        test_df: Original test DataFrame
        verbose: Print progress messages
        
    Returns:
        Dictionary of evaluation metrics
    """
    if verbose:
        print_section("STEP 7: MODEL EVALUATION")
    
    # Generate raw predictions
    raw_preds = ensemble.predict(X_test)
    
    # Compute metrics on raw predictions
    mae_raw = mean_absolute_error(y_test, raw_preds)
    rmse_raw = np.sqrt(mean_squared_error(y_test, raw_preds))
    r2_raw = r2_score(y_test, raw_preds)
    
    # Add predictions to test dataframe for race-by-race ranking
    test_df_copy = test_df.copy()
    test_df_copy['raw_pred'] = raw_preds
    
    # Rank predictions per race to get 1-20 integer positions
    # Use method='average' to avoid arbitrary ordering of tied predictions
    test_df_copy['ranked_pred'] = test_df_copy.groupby(['season', 'round'])['raw_pred'].rank(method='average')
    
    # Compute metrics on ranked predictions
    mae_ranked = mean_absolute_error(test_df_copy[TARGET_COL], test_df_copy['ranked_pred'])
    rmse_ranked = np.sqrt(mean_squared_error(test_df_copy[TARGET_COL], test_df_copy['ranked_pred']))
    r2_ranked = r2_score(test_df_copy[TARGET_COL], test_df_copy['ranked_pred'])
    
    metrics = {
        'mae_raw': float(mae_raw),
        'rmse_raw': float(rmse_raw),
        'r2_raw': float(r2_raw),
        'mae_ranked': float(mae_ranked),
        'rmse_ranked': float(rmse_ranked),
        'r2_ranked': float(r2_ranked),
        'test_samples': len(test_df),
        'test_races': test_df.groupby(['season', 'round']).ngroups
    }
    
    if verbose:
        print("Raw Predictions (Continuous):")
        print(f"  MAE:  {mae_raw:.4f} positions")
        print(f"  RMSE: {rmse_raw:.4f} positions")
        print(f"  R²:   {r2_raw:.4f}")
        
        print("\nRanked Predictions (Per-Race Integer Positions):")
        print(f"  MAE:  {mae_ranked:.4f} positions")
        print(f"  RMSE: {rmse_ranked:.4f} positions")
        print(f"  R²:   {r2_ranked:.4f}")
        
        print("\n" + "-" * 80)
        print("TARGET THRESHOLDS:")
        print(f"  MAE < 4.60: {'✓ PASS' if mae_ranked < 4.60 else '✗ FAIL'}")
        print(f"  R² > 0.38:  {'✓ PASS' if r2_ranked > 0.38 else '✗ FAIL'}")
        print("-" * 80)
    
    return metrics


def save_artifacts(
    ensemble: F1EnsembleRegressor,
    preprocessor,
    feature_pipeline: FeaturePipeline,
    metrics: dict,
    cv_results: dict,
    output_dir: Path,
    verbose: bool = True
) -> None:
    """
    Save trained models and metadata to disk.
    
    Args:
        ensemble: Trained ensemble model
        preprocessor: Fitted feature preprocessor
        feature_pipeline: Feature engineering pipeline
        metrics: Evaluation metrics
        cv_results: Cross-validation results (optional)
        output_dir: Directory to save artifacts
        verbose: Print progress messages
    """
    if verbose:
        print_section("STEP 8: ARTIFACT SERIALIZATION")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save models
    ensemble_path = output_dir / "ensemble_model.joblib"
    preprocessor_path = output_dir / "preprocessor.joblib"
    pipeline_path = output_dir / "feature_pipeline.joblib"
    
    joblib.dump(ensemble, ensemble_path)
    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(feature_pipeline, pipeline_path)
    
    # Save metadata
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'cutoff_year': TRAIN_VAL_CUTOFF_YEAR,
        'feature_count': len(FEATURE_COLS),
        'categorical_features': CATEGORICAL_FEATURES,
        'numerical_features': NUMERICAL_FEATURES,
        'era_weights': ERA_WEIGHTS,
        **metrics
    }
    
    # Add CV results if available
    if cv_results:
        metadata['cross_validation'] = {
            'mae_mean': cv_results['mae_mean'],
            'mae_std': cv_results['mae_std'],
            'r2_mean': cv_results['r2_mean'],
            'r2_std': cv_results['r2_std']
        }
    
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    if verbose:
        print(f"Artifacts saved to: {output_dir}")
        print(f"  ✓ {ensemble_path.name} ({ensemble_path.stat().st_size / 1024:.1f} KB)")
        print(f"  ✓ {preprocessor_path.name} ({preprocessor_path.stat().st_size / 1024:.1f} KB)")
        print(f"  ✓ {pipeline_path.name} ({pipeline_path.stat().st_size / 1024:.1f} KB)")
        print(f"  ✓ {metadata_path.name} ({metadata_path.stat().st_size / 1024:.1f} KB)")


def main():
    """Main training pipeline execution."""
    parser = argparse.ArgumentParser(
        description='F1-Predict: Train Dual-Branch Ensemble Model'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=str(DATA_DIR),
        help='Directory containing raw CSV files'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=str(MODELS_DIR),
        help='Directory to save trained models'
    )
    parser.add_argument(
        '--cutoff-year',
        type=int,
        default=TRAIN_VAL_CUTOFF_YEAR,
        help='Year to split train/test (default: 2023)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        default=True,
        help='Print detailed progress'
    )
    parser.add_argument(
        '--no-cv',
        action='store_true',
        default=False,
        help='Disable cross-validation (faster training)'
    )
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    
    print_section("F1-PREDICT: MODEL TRAINING PIPELINE", char="=", width=80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Data Directory: {data_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Train/Test Cutoff: {args.cutoff_year}")
    
    try:
        # Step 1: Load and preprocess data
        df_clean = load_and_preprocess_data(data_dir, verbose=args.verbose)
        
        # Step 2: Engineer features
        df_featured = engineer_features(df_clean, verbose=args.verbose)
        
        # Step 3: Create train/test split
        X_train, X_test, y_train, y_test, train_df, test_df, train_seasons = create_train_test_split(
            df_featured, args.cutoff_year, verbose=args.verbose
        )
        
        # Step 4: Compute era weights
        sample_weights = compute_era_weights(train_seasons, verbose=args.verbose)
        
        # Step 5: Build and fit preprocessor
        preprocessor, X_train_trans, X_test_trans = build_and_fit_preprocessor(
            X_train, X_test, verbose=args.verbose
        )
        
        # Step 6: Train ensemble with cross-validation
        ensemble, cv_results = train_ensemble_model(
            X_train_trans, y_train, sample_weights, train_seasons, 
            enable_cv=not args.no_cv,
            n_cv_splits=CV_N_SPLITS,
            era_boundaries=CV_ERA_BOUNDARIES,
            verbose=args.verbose
        )
        
        # Step 7: Evaluate model
        metrics = evaluate_model(ensemble, X_test_trans, y_test, test_df, verbose=args.verbose)
        
        # Step 8: Save artifacts
        # Note: We need to recreate feature_pipeline for serialization
        feature_pipeline = FeaturePipeline()
        save_artifacts(ensemble, preprocessor, feature_pipeline, metrics, cv_results, output_dir, verbose=args.verbose)
        
        # Final summary
        print_section("TRAINING COMPLETE", char="=", width=80)
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\n✓ Models trained and saved to: {output_dir}")
        print(f"✓ Ranked MAE: {metrics['mae_ranked']:.4f} | R²: {metrics['r2_ranked']:.4f}")
        
        return 0
        
    except Exception as e:
        print(f"\n✗ Training failed with error:")
        print(f"  {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
