"""
Unit Tests for F1-Predict Data Preprocessing Module.

Tests the comprehensive data preprocessing pipeline including:
- Data merging
- Chronological sorting
- Target variable cleaning
- Grid position handling
- Driver age calculations
- DNF status categorization
- Missing value handling
- Output validation
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.cleaner import DataPreprocessor, preprocess_f1_data


@pytest.fixture
def sample_results():
    """Create sample results data for testing."""
    return pd.DataFrame({
        'season': [2023, 2023, 2023, 2023, 2024, 2024],
        'round': [1, 1, 1, 2, 1, 1],
        'driver_id': ['hamilton', 'verstappen', 'leclerc', 'hamilton', 'verstappen', 'norris'],
        'constructor_id': ['mercedes', 'red_bull', 'ferrari', 'mercedes', 'red_bull', 'mclaren'],
        'grid': [3, 1, 2, 5, 1, 0],  # Note: grid=0 is pit lane start
        'position': [2, 1, 3, '\\N', 1, 2],  # Note: \\N is DNF
        'status': ['Finished', 'Finished', '+1 Lap', 'Engine', 'Finished', 'Finished'],
        'points': [18, 25, 15, 0, 25, 18]
    })


@pytest.fixture
def sample_races():
    """Create sample race data for testing."""
    base_date = datetime(2023, 3, 5)
    return pd.DataFrame({
        'season': [2023, 2023, 2024],
        'round': [1, 2, 1],
        'circuit_id': ['bahrain', 'jeddah', 'bahrain'],
        'race_name': ['Bahrain GP', 'Saudi Arabian GP', 'Bahrain GP'],
        'date': [
            base_date.strftime('%Y-%m-%d'),
            (base_date + timedelta(days=7)).strftime('%Y-%m-%d'),
            (base_date + timedelta(days=365)).strftime('%Y-%m-%d')
        ]
    })


@pytest.fixture
def sample_drivers():
    """Create sample driver data for testing."""
    return pd.DataFrame({
        'driver_id': ['hamilton', 'verstappen', 'leclerc', 'norris'],
        'dob': ['1985-01-07', '1997-09-30', '1997-10-16', '1999-11-13'],
        'nationality': ['British', 'Dutch', 'Monegasque', 'British']
    })


@pytest.fixture
def sample_circuits():
    """Create sample circuit data for testing."""
    return pd.DataFrame({
        'circuit_id': ['bahrain', 'jeddah', 'monaco'],
        'circuit_name': ['Bahrain International Circuit', 'Jeddah Corniche Circuit', 'Circuit de Monaco'],
        'country': ['Bahrain', 'Saudi Arabia', 'Monaco']
    })


@pytest.fixture
def preprocessor():
    """Create a DataPreprocessor instance."""
    return DataPreprocessor(verbose=False)


class TestDataMerging:
    """Test suite for contextual data merging."""
    
    def test_merge_races(self, preprocessor, sample_results, sample_races):
        """Test merging race metadata."""
        df = preprocessor.merge_contextual_data(
            sample_results, sample_races, 
            pd.DataFrame({'driver_id': [], 'dob': []})
        )
        
        assert 'date' in df.columns
        assert 'circuit_id' in df.columns
        assert len(df) == len(sample_results)
    
    def test_merge_drivers(self, preprocessor, sample_results, sample_races, sample_drivers):
        """Test merging driver metadata."""
        df = preprocessor.merge_contextual_data(
            sample_results, sample_races, sample_drivers
        )
        
        assert 'dob' in df.columns
        assert len(df) == len(sample_results)
    
    def test_merge_circuits(self, preprocessor, sample_results, sample_races, 
                           sample_drivers, sample_circuits):
        """Test merging circuit metadata."""
        df = preprocessor.merge_contextual_data(
            sample_results, sample_races, sample_drivers, sample_circuits
        )
        
        assert 'circuit_name' in df.columns
        assert 'country' in df.columns


class TestChronologicalSorting:
    """Test suite for chronological sorting."""
    
    def test_sorting_by_season_round_position(self, preprocessor, sample_results, 
                                              sample_races, sample_drivers):
        """Test that data is sorted chronologically."""
        # Merge first
        df = preprocessor.merge_contextual_data(sample_results, sample_races, sample_drivers)
        df['position'] = pd.to_numeric(df['position'], errors='coerce')
        df = df.dropna(subset=['position'])
        
        # Sort
        df_sorted = preprocessor.enforce_chronological_sorting(df)
        
        # Verify sorting
        assert df_sorted['season'].is_monotonic_increasing
        # Check within each season
        for season in df_sorted['season'].unique():
            season_data = df_sorted[df_sorted['season'] == season]
            assert season_data['round'].is_monotonic_increasing
    
    def test_preserves_all_rows(self, preprocessor, sample_results, sample_races, sample_drivers):
        """Test that sorting doesn't lose rows."""
        df = preprocessor.merge_contextual_data(sample_results, sample_races, sample_drivers)
        df['position'] = pd.to_numeric(df['position'], errors='coerce')
        df = df.dropna(subset=['position'])
        
        initial_len = len(df)
        df_sorted = preprocessor.enforce_chronological_sorting(df)
        
        assert len(df_sorted) == initial_len


class TestTargetVariableCleaning:
    """Test suite for position (target variable) cleaning."""
    
    def test_converts_position_to_numeric(self, preprocessor, sample_results):
        """Test that position is converted to numeric type."""
        df = sample_results.copy()
        df_cleaned = preprocessor.clean_target_variable(df)
        
        assert pd.api.types.is_numeric_dtype(df_cleaned['position'])
    
    def test_removes_dnf_rows(self, preprocessor, sample_results):
        """Test that rows with no position (DNF) are removed."""
        df = sample_results.copy()
        initial_dnf_count = (df['position'] == '\\N').sum()
        
        df_cleaned = preprocessor.clean_target_variable(df)
        
        # Should have removed DNF rows
        assert len(df_cleaned) == len(df) - initial_dnf_count
        assert df_cleaned['position'].notna().all()
    
    def test_position_order_fallback(self, preprocessor):
        """Test that positionOrder is used when position is missing."""
        df = pd.DataFrame({
            'position': [1, np.nan, 3],
            'positionOrder': [1, 2, 3]
        })
        
        df_cleaned = preprocessor.clean_target_variable(df)
        
        # Should have 3 rows (no NaNs after fallback)
        assert len(df_cleaned) == 3


class TestGridCleaning:
    """Test suite for grid position cleaning."""
    
    def test_pit_lane_start_handling(self, preprocessor, sample_results):
        """Test that pit lane starts (grid=0) are handled correctly."""
        df = sample_results.copy()
        df_cleaned = preprocessor.clean_starting_grid(df)
        
        # No grid positions should be 0
        assert (df_cleaned['grid'] != 0).all()
    
    def test_grid_is_integer(self, preprocessor, sample_results):
        """Test that grid is converted to integer type."""
        df = sample_results.copy()
        df_cleaned = preprocessor.clean_starting_grid(df)
        
        assert pd.api.types.is_integer_dtype(df_cleaned['grid'])
    
    def test_missing_grid_handling(self, preprocessor):
        """Test that missing grid positions are filled."""
        df = pd.DataFrame({
            'season': [2023, 2023, 2023],
            'round': [1, 1, 1],
            'grid': [1, np.nan, 3]
        })
        
        df_cleaned = preprocessor.clean_starting_grid(df)
        
        # Should have no NaN values
        assert df_cleaned['grid'].notna().all()


class TestDriverAge:
    """Test suite for driver age calculations."""
    
    def test_age_calculation(self, preprocessor, sample_results, sample_races, sample_drivers):
        """Test that driver age is calculated correctly."""
        df = preprocessor.merge_contextual_data(sample_results, sample_races, sample_drivers)
        df_with_age = preprocessor.compute_driver_age(df)
        
        assert 'driver_age_years' in df_with_age.columns
        assert 'driver_age_days' in df_with_age.columns
        
        # Ages should be reasonable (18-50 years for F1 drivers)
        valid_ages = df_with_age['driver_age_years'].dropna()
        assert (valid_ages >= 15).all() and (valid_ages <= 60).all()
    
    def test_date_conversion(self, preprocessor, sample_results, sample_races, sample_drivers):
        """Test that dates are converted to datetime."""
        df = preprocessor.merge_contextual_data(sample_results, sample_races, sample_drivers)
        df_with_age = preprocessor.compute_driver_age(df)
        
        assert pd.api.types.is_datetime64_any_dtype(df_with_age['date'])
        assert pd.api.types.is_datetime64_any_dtype(df_with_age['dob'])


class TestStatusCategorization:
    """Test suite for DNF status categorization."""
    
    def test_finished_categorization(self, preprocessor):
        """Test that finished statuses are categorized correctly."""
        df = pd.DataFrame({
            'status': ['Finished', '+1 Lap', '+2 Laps', 'Finished']
        })
        
        df_categorized = preprocessor.categorize_dnf_status(df)
        
        assert (df_categorized['status_category'] == 'Finished').all()
    
    def test_crash_categorization(self, preprocessor):
        """Test that crash statuses are categorized correctly."""
        df = pd.DataFrame({
            'status': ['Collision', 'Accident', 'Spun off', 'Collision damage']
        })
        
        df_categorized = preprocessor.categorize_dnf_status(df)
        
        assert (df_categorized['status_category'] == 'Crash').all()
    
    def test_mechanical_categorization(self, preprocessor):
        """Test that mechanical failures are categorized correctly."""
        df = pd.DataFrame({
            'status': ['Engine', 'Gearbox', 'Hydraulics', 'Electrical', 'Brakes']
        })
        
        df_categorized = preprocessor.categorize_dnf_status(df)
        
        assert (df_categorized['status_category'] == 'Mechanical').all()
    
    def test_status_distribution(self, preprocessor, sample_results):
        """Test that status distribution is tracked."""
        df = preprocessor.categorize_dnf_status(sample_results)
        
        stats = preprocessor.preprocessing_stats
        assert 'status_distribution' in stats
        assert isinstance(stats['status_distribution'], dict)


class TestMissingValues:
    """Test suite for missing value handling."""
    
    def test_preserves_informative_missing(self, preprocessor):
        """Test that NaN values are preserved when informative."""
        df = pd.DataFrame({
            'season': [2023, 2023],
            'round': [1, 1],
            'grid': [1, 2],
            'position': [1, 2],
            'driver_age_years': [25.5, np.nan],  # Rookie has no age data
            'driver_id': ['driver1', 'driver2'],
            'constructor_id': ['team1', 'team2'],
            'circuit_id': ['circuit1', 'circuit1']
        })
        
        df_handled = preprocessor.handle_missing_values(df)
        
        # Should preserve NaN in driver_age_years (informative)
        assert df_handled['driver_age_years'].isna().any()
    
    def test_missing_report(self, preprocessor):
        """Test that missing values are reported."""
        df = pd.DataFrame({
            'season': [2023],
            'round': [1],
            'grid': [1],
            'position': [1],
            'driver_age_years': [np.nan],
            'driver_id': ['driver1'],
            'constructor_id': ['team1'],
            'circuit_id': ['circuit1']
        })
        
        preprocessor.handle_missing_values(df)
        
        stats = preprocessor.preprocessing_stats
        assert 'missing_values_report' in stats


class TestColumnDropping:
    """Test suite for dropping unnecessary columns."""
    
    def test_drops_text_columns(self, preprocessor):
        """Test that text-heavy columns are dropped."""
        df = pd.DataFrame({
            'position': [1],
            'time_text': ['1:32:11.345'],
            'position_text': ['1'],
            'fastest_lap': ['1:22.345'],
            'driver_code': ['HAM']
        })
        
        df_cleaned = preprocessor.drop_unnecessary_columns(df)
        
        # Text columns should be removed
        assert 'time_text' not in df_cleaned.columns
        assert 'position_text' not in df_cleaned.columns
        assert 'fastest_lap' not in df_cleaned.columns
        assert 'driver_code' not in df_cleaned.columns
        
        # Essential column should remain
        assert 'position' in df_cleaned.columns
    
    def test_tracks_dropped_columns(self, preprocessor):
        """Test that dropped columns are tracked."""
        df = pd.DataFrame({
            'position': [1],
            'time_text': ['1:32:11.345']
        })
        
        preprocessor.drop_unnecessary_columns(df)
        
        stats = preprocessor.preprocessing_stats
        assert 'dropped_columns' in stats
        assert 'time_text' in stats['dropped_columns']


class TestValidation:
    """Test suite for output validation."""
    
    def test_valid_dataframe_passes(self, preprocessor):
        """Test that valid dataframe passes validation."""
        df = pd.DataFrame({
            'season': [2023, 2023],
            'round': [1, 1],
            'driver_id': ['driver1', 'driver2'],
            'constructor_id': ['team1', 'team2'],
            'circuit_id': ['circuit1', 'circuit1'],
            'grid': [1, 2],
            'position': [1, 2],
            'driver_age_years': [25.5, 30.2]
        })
        
        passed, issues = preprocessor.validate_output(df)
        
        assert passed
        assert len(issues) == 0
    
    def test_detects_missing_position(self, preprocessor):
        """Test that missing position values are detected."""
        df = pd.DataFrame({
            'season': [2023],
            'round': [1],
            'driver_id': ['driver1'],
            'constructor_id': ['team1'],
            'circuit_id': ['circuit1'],
            'grid': [1],
            'position': [np.nan]
        })
        
        passed, issues = preprocessor.validate_output(df)
        
        assert not passed
        assert any('position' in issue.lower() for issue in issues)
    
    def test_detects_missing_columns(self, preprocessor):
        """Test that missing required columns are detected."""
        df = pd.DataFrame({
            'season': [2023],
            'round': [1]
        })
        
        passed, issues = preprocessor.validate_output(df)
        
        assert not passed
        assert any('missing required columns' in issue.lower() for issue in issues)


class TestFullPipeline:
    """Integration tests for the complete preprocessing pipeline."""
    
    def test_full_pipeline_execution(self, preprocessor, sample_results, 
                                     sample_races, sample_drivers, sample_circuits):
        """Test that the full pipeline executes without errors."""
        df = preprocessor.preprocess(sample_results, sample_races, 
                                     sample_drivers, sample_circuits)
        
        # Check that we have output
        assert len(df) > 0
        
        # Check that key columns exist
        required_cols = ['season', 'round', 'driver_id', 'constructor_id', 
                        'circuit_id', 'grid', 'position']
        for col in required_cols:
            assert col in df.columns
    
    def test_pipeline_statistics_collected(self, preprocessor, sample_results,
                                          sample_races, sample_drivers):
        """Test that preprocessing statistics are collected."""
        preprocessor.preprocess(sample_results, sample_races, sample_drivers)
        
        stats = preprocessor.get_preprocessing_report()
        
        # Should have statistics
        assert len(stats) > 0
        assert 'validation_passed' in stats
    
    def test_chronological_integrity_maintained(self, preprocessor, sample_results,
                                               sample_races, sample_drivers):
        """Test that chronological order is maintained throughout pipeline."""
        df = preprocessor.preprocess(sample_results, sample_races, sample_drivers)
        
        # Check that data is sorted
        assert df['season'].is_monotonic_increasing or \
               df.groupby('season')['round'].apply(lambda x: x.is_monotonic_increasing).all()


class TestConvenienceFunction:
    """Test the convenience function for file-based preprocessing."""
    
    def test_preprocess_from_files(self, tmp_path, sample_results, sample_races, sample_drivers):
        """Test preprocessing directly from CSV files."""
        # Write sample data to temporary files
        results_path = tmp_path / "results.csv"
        races_path = tmp_path / "races.csv"
        drivers_path = tmp_path / "drivers.csv"
        
        sample_results.to_csv(results_path, index=False)
        sample_races.to_csv(races_path, index=False)
        sample_drivers.to_csv(drivers_path, index=False)
        
        # Run preprocessing
        df = preprocess_f1_data(
            str(results_path),
            str(races_path),
            str(drivers_path),
            verbose=False
        )
        
        # Should have processed data
        assert len(df) > 0
        assert 'position' in df.columns


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
