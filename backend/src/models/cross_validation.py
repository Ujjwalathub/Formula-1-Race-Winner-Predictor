"""
Time-Series Cross-Validation Module for F1-Predict.

Implements **Expanding Window Cross-Validation** that respects temporal ordering
to prevent look-ahead bias and data leakage. This is mandatory for motorsport data
because features like driver_recent_form are built from historical rolling windows.

⚠️ WARNING: Standard K-Fold Cross-Validation is STRICTLY FORBIDDEN.
Random shuffling would allow the model to "see the future" when predicting past races,
resulting in artificially inflated R² scores that are invalid.

Expanding Window Methodology:
    Fold 1: Train [1950-1967] → Test [1968-1985]
    Fold 2: Train [1950-1985] → Test [1986-2003] (window expands)
    Fold 3: Train [1950-2003] → Test [2004-2021] (window expands again)
    Final:  Train [1950-2022] → Test [2023-2026] (held-out test set)

Each fold's training set EXPANDS to include all prior data, ensuring the model
learns from the maximum available historical context while testing on the immediate
chronological future.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Iterator, Optional
from sklearn.base import BaseEstimator
from sklearn.metrics import mean_absolute_error, r2_score


class ExpandingWindowTimeSeriesSplit:
    """
    Expanding Window Time-Series Cross-Validation Splitter.
    
    Unlike standard K-Fold, this splitter:
    1. Respects chronological order (no random shuffling)
    2. Expands the training window on each fold (Train 1 ⊂ Train 2 ⊂ Train 3)
    3. Tests on the immediate chronological future only
    
    This prevents look-ahead bias where the model trains on 2021 data
    and evaluates on 2018 data, which would invalidate rolling features.
    
    Example with 3 splits on seasons 1950-2022:
        Fold 1: Train [1950-1967], Test [1968-1985]  (Early F1 era)
        Fold 2: Train [1950-1985], Test [1986-2003]  (Modern regulations begin)
        Fold 3: Train [1950-2003], Test [2004-2021]  (Hybrid era)
    
    The increasing R² scores across folds validate that the model is learning
    the sport's evolution (reliability improvements, team hierarchies, aero dominance)
    without peeking at future data.
    """
    
    def __init__(
        self,
        n_splits: int = 3,
        era_boundaries: Optional[List[int]] = None,
        min_train_size: Optional[int] = None
    ):
        """
        Initialize expanding window splitter.
        
        Args:
            n_splits: Number of chronological folds
            era_boundaries: Optional list of year boundaries for manual era splits
                           e.g., [1967, 1985, 2003, 2021] for historical F1 eras
            min_train_size: Minimum number of seasons in training set (default: computed)
        """
        self.n_splits = n_splits
        self.era_boundaries = era_boundaries
        self.min_train_size = min_train_size
    
    def split(
        self,
        df: pd.DataFrame,
        season_col: str = 'season'
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, int, int, int, int]]:
        """
        Generate expanding window train/test indices.
        
        Args:
            df: DataFrame with season column
            season_col: Name of season/year column
            
        Yields:
            Tuples of (train_indices, test_indices, train_start_year, train_end_year,
                      test_start_year, test_end_year)
        """
        # Get unique seasons sorted
        seasons = sorted(df[season_col].unique())
        n_seasons = len(seasons)
        min_year = seasons[0]
        max_year = seasons[-1]
        
        # Use era boundaries if provided, otherwise compute equal splits
        if self.era_boundaries:
            boundaries = [min_year] + self.era_boundaries + [max_year]
            
            # Validate boundaries
            if not all(boundaries[i] < boundaries[i+1] for i in range(len(boundaries)-1)):
                raise ValueError("Era boundaries must be strictly increasing")
            
            # Generate splits based on era boundaries
            for i in range(len(boundaries) - 2):
                train_start = boundaries[0]
                train_end = boundaries[i + 1]
                test_start = boundaries[i + 1] + 1
                test_end = boundaries[i + 2]
                
                # Get seasons for this split
                train_seasons = [s for s in seasons if train_start <= s <= train_end]
                test_seasons = [s for s in seasons if test_start <= s <= test_end]
                
                if not train_seasons or not test_seasons:
                    continue
                
                # Convert to indices
                train_mask = df[season_col].isin(train_seasons)
                test_mask = df[season_col].isin(test_seasons)
                
                train_idx = np.where(train_mask)[0]
                test_idx = np.where(test_mask)[0]
                
                yield train_idx, test_idx, train_start, train_end, test_start, test_end
        
        else:
            # Compute dynamic expanding window splits
            # Ensure minimum training size (e.g., at least 30% of data)
            min_train = self.min_train_size if self.min_train_size else max(5, n_seasons // 4)
            
            # Calculate test fold size
            remaining_seasons = n_seasons - min_train
            test_size = remaining_seasons // self.n_splits
            
            if test_size < 1:
                raise ValueError(
                    f"Not enough seasons ({n_seasons}) for {self.n_splits} splits "
                    f"with min_train_size={min_train}"
                )
            
            # Generate expanding window splits
            for i in range(self.n_splits):
                # Training window expands on each fold
                train_end_idx = min_train + (i * test_size)
                test_start_idx = train_end_idx
                test_end_idx = test_start_idx + test_size
                
                # Ensure we don't exceed available data
                if test_end_idx > n_seasons:
                    test_end_idx = n_seasons
                
                if test_start_idx >= n_seasons:
                    break
                
                # Get seasons for this split
                train_seasons = seasons[:train_end_idx]
                test_seasons = seasons[test_start_idx:test_end_idx]
                
                if not test_seasons:
                    continue
                
                # Convert to indices
                train_mask = df[season_col].isin(train_seasons)
                test_mask = df[season_col].isin(test_seasons)
                
                train_idx = np.where(train_mask)[0]
                test_idx = np.where(test_mask)[0]
                
                train_start = train_seasons[0]
                train_end = train_seasons[-1]
                test_start = test_seasons[0]
                test_end = test_seasons[-1]
                
                yield train_idx, test_idx, train_start, train_end, test_start, test_end


# Legacy alias for backward compatibility
class TimeSeriesSplit(ExpandingWindowTimeSeriesSplit):
    """
    Legacy alias for ExpandingWindowTimeSeriesSplit.
    Maintained for backward compatibility.
    """
    pass


def cross_validate_timeseries(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    seasons: np.ndarray,
    sample_weights: np.ndarray = None,
    n_splits: int = 3,
    era_boundaries: Optional[List[int]] = None,
    verbose: bool = True
) -> dict:
    """
    Perform expanding window time-series cross-validation.
    
    This is the ONLY valid cross-validation method for F1-Predict because:
    1. Rolling features (driver_recent_form) depend on historical data
    2. Random shuffling would create look-ahead bias (train on 2021, test on 2018)
    3. The expanding window ensures the model sees maximum historical context
    
    Methodology:
        Each fold's training set EXPANDS to include all prior test data.
        This simulates real-world deployment where we continuously accumulate
        historical data and predict the immediate future.
    
    Args:
        model: Sklearn-compatible model (must have fit and predict methods)
        X: Feature matrix (preprocessed)
        y: Target vector (finishing positions)
        seasons: Season/year array for temporal splitting
        sample_weights: Era-based sample weights (apply to training data only)
        n_splits: Number of CV folds (default: 3 for historical F1 eras)
        era_boundaries: Optional list of year boundaries for manual era splits
                       e.g., [1967, 1985, 2003] creates 3 folds with fixed boundaries
        verbose: Print detailed progress and metrics
        
    Returns:
        Dictionary with cross-validation results including fold-wise metrics
        and aggregated statistics (mean ± std)
    """
    # Create DataFrame for splitting
    df_temp = pd.DataFrame({'season': seasons})
    
    # Initialize expanding window splitter
    splitter = ExpandingWindowTimeSeriesSplit(
        n_splits=n_splits,
        era_boundaries=era_boundaries
    )
    
    # Storage for results
    fold_scores = {
        'mae': [],
        'r2': [],
        'train_size': [],
        'test_size': [],
        'train_years': [],
        'test_years': []
    }
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"EXPANDING WINDOW TIME-SERIES CROSS-VALIDATION".center(80))
        print(f"{'='*80}\n")
        if era_boundaries:
            print(f"Using manual era boundaries: {era_boundaries}")
        else:
            print(f"Using automatic {n_splits}-fold expanding window split")
        print(f"\n⚠️  Standard K-Fold is FORBIDDEN for time-series data")
        print(f"   Random shuffling would leak future data into training\n")
        print("-" * 80)
    
    # Perform cross-validation
    for fold_idx, (train_idx, test_idx, train_start, train_end, test_start, test_end) in enumerate(
        splitter.split(df_temp), 1
    ):
        # Split data
        X_train_fold = X[train_idx]
        y_train_fold = y[train_idx]
        X_test_fold = X[test_idx]
        y_test_fold = y[test_idx]
        
        # Get fold sample weights (apply era weighting to training data)
        if sample_weights is not None:
            weights_fold = sample_weights[train_idx]
        else:
            weights_fold = None
        
        # Clone and train model
        from sklearn.base import clone
        model_fold = clone(model)
        
        if weights_fold is not None:
            model_fold.fit(X_train_fold, y_train_fold, sample_weight=weights_fold)
        else:
            model_fold.fit(X_train_fold, y_train_fold)
        
        # Predict and evaluate
        y_pred_fold = model_fold.predict(X_test_fold)
        
        mae_fold = mean_absolute_error(y_test_fold, y_pred_fold)
        r2_fold = r2_score(y_test_fold, y_pred_fold)
        
        # Store results
        fold_scores['mae'].append(mae_fold)
        fold_scores['r2'].append(r2_fold)
        fold_scores['train_size'].append(len(train_idx))
        fold_scores['test_size'].append(len(test_idx))
        fold_scores['train_years'].append((train_start, train_end))
        fold_scores['test_years'].append((test_start, test_end))
        
        if verbose:
            # Interpret results based on historical F1 eras
            era_interpretation = ""
            if test_end <= 1985:
                era_interpretation = " (High DNF era: R² limited by mechanical unreliability)"
            elif test_end <= 2003:
                era_interpretation = " (Transitional era: Improving reliability)"
            elif test_end <= 2021:
                era_interpretation = " (Modern era: Near-perfect reliability, pace dominates)"
            
            print(f"\nFold {fold_idx}/{n_splits}:{era_interpretation}")
            print(f"  Training:   {train_start:4d}–{train_end:4d}  ({len(train_idx):6,} samples)")
            print(f"  Test:       {test_start:4d}–{test_end:4d}  ({len(test_idx):6,} samples)")
            print(f"  MAE:  {mae_fold:6.4f}  |  R²: {r2_fold:7.4f}")
            
            # Highlight improving R² trend (validates no data leakage)
            if fold_idx > 1 and r2_fold > fold_scores['r2'][-2]:
                print(f"  ✓ R² increased from previous fold (model learning sport evolution)")
    
    if verbose:
        print("\n" + "-" * 80)
    
    # Compute aggregated statistics
    cv_results = {
        'mae_mean': np.mean(fold_scores['mae']),
        'mae_std': np.std(fold_scores['mae']),
        'r2_mean': np.mean(fold_scores['r2']),
        'r2_std': np.std(fold_scores['r2']),
        'fold_scores': fold_scores
    }
    
    if verbose:
        print(f"\nCross-Validation Summary (Mean ± Std):")
        print(f"  MAE: {cv_results['mae_mean']:.4f} ± {cv_results['mae_std']:.4f}")
        print(f"  R²:  {cv_results['r2_mean']:.4f} ± {cv_results['r2_std']:.4f}")
        print("\n" + "=" * 80)
        
        # Educational note
        print("\n📊 Interpreting Cross-Validation Results:")
        print("   • Increasing R² across folds: Model successfully learns sport evolution")
        print("   • Low R² in early folds: Historical mechanical unreliability (>40% DNF)")
        print("   • High R² in later folds: Modern reliability makes pace predictive")
        print("   • Expanding window prevents look-ahead bias while maximizing training data")
        print("=" * 80 + "\n")
    
    return cv_results


def ensemble_cross_validate(
    ensemble_model,
    X: np.ndarray,
    y: np.ndarray,
    seasons: np.ndarray,
    sample_weights: np.ndarray = None,
    n_splits: int = 3,
    era_boundaries: Optional[List[int]] = None,
    verbose: bool = True
) -> dict:
    """
    Cross-validate ensemble model using expanding window methodology.
    
    This wrapper handles F1EnsembleRegressor and VotingRegressor instances,
    applying era-based sample weighting during training on each fold.
    
    Args:
        ensemble_model: F1EnsembleRegressor or VotingRegressor instance
        X: Feature matrix (preprocessed)
        y: Target vector
        seasons: Season array for temporal splitting
        sample_weights: Era-based sample weights
        n_splits: Number of CV folds (default: 3)
        era_boundaries: Optional manual era boundaries for historical F1 splits
                       e.g., [1967, 1985, 2003] for classic/modern/hybrid eras
        verbose: Print detailed progress
        
    Returns:
        Dictionary with CV results and fold-wise metrics
        
    Example:
        >>> ensemble = F1EnsembleRegressor()
        >>> cv_results = ensemble_cross_validate(
        ...     ensemble, X_train, y_train, train_seasons,
        ...     sample_weights=era_weights,
        ...     era_boundaries=[1967, 1985, 2003]
        ... )
        >>> print(f"Mean R²: {cv_results['r2_mean']:.4f}")
    """
    return cross_validate_timeseries(
        model=ensemble_model,
        X=X,
        y=y,
        seasons=seasons,
        sample_weights=sample_weights,
        n_splits=n_splits,
        era_boundaries=era_boundaries,
        verbose=verbose
    )
