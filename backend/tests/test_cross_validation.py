"""
Unit tests for time-series cross-validation module.

Tests the ExpandingWindowTimeSeriesSplit class to ensure:
1. Training sets expand on each fold
2. No data leakage (train < test chronologically)
3. Era boundaries are respected
4. All data points are used across folds
"""

import sys
from pathlib import Path

# Add backend directory to path for imports
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

import pytest
import numpy as np
import pandas as pd
from src.models.cross_validation import (
    ExpandingWindowTimeSeriesSplit,
    cross_validate_timeseries
)


class TestExpandingWindowTimeSeriesSplit:
    """Test suite for expanding window time-series splitter."""
    
    def test_automatic_splits(self):
        """Test automatic equal-sized expanding window splits."""
        # Create test data with 10 seasons
        df = pd.DataFrame({
            'season': np.repeat(range(2000, 2010), 10),  # 10 years, 10 samples each
            'value': np.random.randn(100)
        })
        
        splitter = ExpandingWindowTimeSeriesSplit(n_splits=3)
        splits = list(splitter.split(df))
        
        # Should generate 3 splits
        assert len(splits) == 3
        
        # Check expanding window property
        prev_train_size = 0
        for i, (train_idx, test_idx, train_start, train_end, test_start, test_end) in enumerate(splits):
            # Training set should expand
            assert len(train_idx) > prev_train_size
            prev_train_size = len(train_idx)
            
            # No overlap between train and test
            assert len(set(train_idx) & set(test_idx)) == 0
            
            # Chronological ordering: all train seasons < all test seasons
            train_seasons = df.iloc[train_idx]['season'].values
            test_seasons = df.iloc[test_idx]['season'].values
            assert np.max(train_seasons) < np.min(test_seasons)
            
            # Year ranges should be correct
            assert train_start == np.min(train_seasons)
            assert train_end == np.max(train_seasons)
            assert test_start == np.min(test_seasons)
            assert test_end == np.max(test_seasons)
    
    def test_era_boundaries(self):
        """Test manual era boundary splits."""
        # Create test data from 1950 to 2022 (F1 history)
        df = pd.DataFrame({
            'season': np.repeat(range(1950, 2023), 5),  # 73 years, 5 samples each
            'value': np.random.randn(73 * 5)
        })
        
        # Use F1 historical era boundaries
        era_boundaries = [1967, 1985, 2003]
        splitter = ExpandingWindowTimeSeriesSplit(
            n_splits=3,
            era_boundaries=era_boundaries
        )
        
        splits = list(splitter.split(df))
        
        # Should generate 3 splits matching era boundaries
        assert len(splits) == 3
        
        # Expected splits:
        # Fold 1: Train [1950-1967], Test [1968-1985]
        # Fold 2: Train [1950-1985], Test [1986-2003]
        # Fold 3: Train [1950-2003], Test [2004-2022]
        expected = [
            (1950, 1967, 1968, 1985),
            (1950, 1985, 1986, 2003),
            (1950, 2003, 2004, 2022)
        ]
        
        for i, (train_idx, test_idx, train_start, train_end, test_start, test_end) in enumerate(splits):
            exp_train_start, exp_train_end, exp_test_start, exp_test_end = expected[i]
            
            assert train_start == exp_train_start
            assert train_end == exp_train_end
            assert test_start == exp_test_start
            assert test_end == exp_test_end
            
            # Verify chronological ordering
            train_seasons = df.iloc[train_idx]['season'].values
            test_seasons = df.iloc[test_idx]['season'].values
            assert np.max(train_seasons) < np.min(test_seasons)
    
    def test_no_data_leakage(self):
        """Verify no future data leaks into training set."""
        df = pd.DataFrame({
            'season': np.repeat(range(2000, 2020), 10),
            'value': np.arange(200)  # Sequential values to detect leakage
        })
        
        splitter = ExpandingWindowTimeSeriesSplit(n_splits=3)
        
        for train_idx, test_idx, train_start, train_end, test_start, test_end in splitter.split(df):
            train_seasons = df.iloc[train_idx]['season'].values
            test_seasons = df.iloc[test_idx]['season'].values
            
            # Critical: No train season should be >= any test season
            assert np.max(train_seasons) < np.min(test_seasons), \
                "Data leakage detected: training set contains future data"
    
    def test_all_data_used(self):
        """Ensure all data points are used across folds."""
        df = pd.DataFrame({
            'season': np.repeat(range(2000, 2020), 10),
            'value': np.random.randn(200)
        })
        
        splitter = ExpandingWindowTimeSeriesSplit(n_splits=3)
        splits = list(splitter.split(df))
        
        # Collect all test indices across folds
        all_test_indices = set()
        for train_idx, test_idx, *_ in splits:
            all_test_indices.update(test_idx)
        
        # Not all indices will be in test sets (early data only in train)
        # But we should cover a significant portion
        coverage = len(all_test_indices) / len(df)
        assert coverage > 0.4, "Less than 40% of data used in test sets"
    
    def test_expanding_property(self):
        """Verify that training sets strictly expand."""
        df = pd.DataFrame({
            'season': np.repeat(range(2000, 2020), 10),
            'value': np.random.randn(200)
        })
        
        splitter = ExpandingWindowTimeSeriesSplit(n_splits=3)
        splits = list(splitter.split(df))
        
        prev_train_seasons = set()
        for train_idx, test_idx, *_ in splits:
            current_train_seasons = set(df.iloc[train_idx]['season'].values)
            
            # Current training set should be a superset of previous
            if prev_train_seasons:
                assert prev_train_seasons.issubset(current_train_seasons), \
                    "Training set did not expand (not a superset of previous)"
            
            prev_train_seasons = current_train_seasons
    
    def test_invalid_boundaries(self):
        """Test that invalid era boundaries raise errors."""
        df = pd.DataFrame({
            'season': np.repeat(range(2000, 2010), 10),
            'value': np.random.randn(100)
        })
        
        # Non-increasing boundaries should fail
        with pytest.raises(ValueError, match="strictly increasing"):
            splitter = ExpandingWindowTimeSeriesSplit(
                era_boundaries=[2005, 2003, 2007]  # Invalid order
            )
            list(splitter.split(df))
    
    def test_min_train_size(self):
        """Test minimum training size constraint."""
        df = pd.DataFrame({
            'season': np.repeat(range(2000, 2010), 10),
            'value': np.random.randn(100)
        })
        
        splitter = ExpandingWindowTimeSeriesSplit(n_splits=3, min_train_size=5)
        splits = list(splitter.split(df))
        
        # First fold should have at least min_train_size seasons
        train_idx, test_idx, train_start, train_end, test_start, test_end = splits[0]
        train_seasons = df.iloc[train_idx]['season'].unique()
        assert len(train_seasons) >= 5


class TestCrossValidationIntegration:
    """Integration tests for cross_validate_timeseries function."""
    
    def test_basic_cv_run(self):
        """Test that CV runs end-to-end without errors."""
        from sklearn.linear_model import Ridge
        
        # Create synthetic F1-like data
        n_samples = 1000
        df = pd.DataFrame({
            'season': np.repeat(range(2000, 2020), 50),
            'feature1': np.random.randn(n_samples),
            'feature2': np.random.randn(n_samples),
            'position': np.random.randint(1, 21, n_samples)
        })
        
        X = df[['feature1', 'feature2']].values
        y = df['position'].values
        seasons = df['season'].values
        
        # Run CV
        model = Ridge()
        results = cross_validate_timeseries(
            model=model,
            X=X,
            y=y,
            seasons=seasons,
            n_splits=3,
            verbose=False
        )
        
        # Verify results structure
        assert 'mae_mean' in results
        assert 'mae_std' in results
        assert 'r2_mean' in results
        assert 'r2_std' in results
        assert 'fold_scores' in results
        
        # Verify fold scores
        fold_scores = results['fold_scores']
        assert len(fold_scores['mae']) == 3
        assert len(fold_scores['r2']) == 3
        assert len(fold_scores['train_size']) == 3
        assert len(fold_scores['test_size']) == 3
    
    def test_cv_with_sample_weights(self):
        """Test CV with era-based sample weights."""
        from sklearn.linear_model import Ridge
        
        # Create synthetic data
        n_samples = 1000
        df = pd.DataFrame({
            'season': np.repeat(range(2000, 2020), 50),
            'feature1': np.random.randn(n_samples),
            'position': np.random.randint(1, 21, n_samples)
        })
        
        X = df[['feature1']].values
        y = df['position'].values
        seasons = df['season'].values
        
        # Create sample weights (modern data weighted higher)
        sample_weights = np.where(seasons >= 2010, 1.0, 0.5)
        
        # Run CV with weights
        model = Ridge()
        results = cross_validate_timeseries(
            model=model,
            X=X,
            y=y,
            seasons=seasons,
            sample_weights=sample_weights,
            n_splits=3,
            verbose=False
        )
        
        assert results is not None
        assert results['mae_mean'] > 0
    
    def test_cv_with_era_boundaries(self):
        """Test CV with F1 historical era boundaries."""
        from sklearn.linear_model import Ridge
        
        # Create data spanning F1 history
        df = pd.DataFrame({
            'season': np.repeat(range(1950, 2023), 10),
            'feature1': np.random.randn(73 * 10),
            'position': np.random.randint(1, 21, 73 * 10)
        })
        
        X = df[['feature1']].values
        y = df['position'].values
        seasons = df['season'].values
        
        # Use F1 era boundaries
        model = Ridge()
        results = cross_validate_timeseries(
            model=model,
            X=X,
            y=y,
            seasons=seasons,
            n_splits=3,
            era_boundaries=[1967, 1985, 2003],
            verbose=False
        )
        
        # Should generate exactly 3 folds matching eras
        assert len(results['fold_scores']['mae']) == 3
        
        # Verify year ranges in fold scores
        fold_years = results['fold_scores']['train_years']
        assert fold_years[0] == (1950, 1967)
        assert fold_years[1] == (1950, 1985)
        assert fold_years[2] == (1950, 2003)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
