"""
F1-Predict: Data Preprocessing & Cleaning Module

This module implements the comprehensive preprocessing pipeline for Formula 1 historical
datasets. It handles data cleaning, missing value treatment, chronological sorting,
and validation before feature engineering.

Key Operations:
1. Merging contextual data (races, drivers, circuits)
2. Chronological sorting to prevent data leakage
3. Cleaning target and feature variables
4. Handling driver age calculations
5. Categorizing DNF statuses
6. Strategic missing value handling
7. Final validation and integrity checks
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Tuple, List
import warnings


class DataPreprocessor:
    """
    Comprehensive data preprocessing and cleaning pipeline for F1 datasets.
    
    This class encapsulates all preprocessing logic following best practices
    for time-series machine learning to prevent data leakage and maintain
    chronological integrity.
    """
    
    def __init__(self, verbose: bool = True):
        """
        Initialize the DataPreprocessor.
        
        Args:
            verbose: If True, print preprocessing progress and validation results
        """
        self.verbose = verbose
        self.preprocessing_stats: Dict[str, any] = {}
        
    def log(self, message: str) -> None:
        """Print log message if verbose mode is enabled."""
        if self.verbose:
            print(f"[DataPreprocessor] {message}")
    
    def merge_contextual_data(
        self,
        results: pd.DataFrame,
        races: pd.DataFrame,
        drivers: pd.DataFrame,
        circuits: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Step 1: Merge contextual data from related tables.
        
        Joins race metadata (season, round, circuit_id, date) and driver metadata
        (date of birth) to the main results fact table.
        
        Args:
            results: Main results DataFrame
            races: Races metadata DataFrame
            drivers: Drivers metadata DataFrame
            circuits: Optional circuits metadata DataFrame
            
        Returns:
            Merged DataFrame with contextual information
        """
        self.log("Step 1: Merging contextual data...")
        
        initial_rows = len(results)
        
        # Merge race information (crucial for getting season, round, and date)
        race_cols = ['season', 'round', 'circuit_id', 'date']
        # Add race_name if available
        if 'race_name' in races.columns:
            race_cols.append('race_name')
        
        df = pd.merge(
            results,
            races[race_cols],
            on=['season', 'round'],
            how='left',
            suffixes=('', '_race')
        )
        
        # Merge driver information (to get date of birth for age calculations)
        driver_cols = ['driver_id', 'dob']
        # Add nationality if available
        if 'nationality' in drivers.columns and 'driver_nationality' not in df.columns:
            driver_cols.append('nationality')
        
        df = pd.merge(
            df,
            drivers[driver_cols],
            on='driver_id',
            how='left',
            suffixes=('', '_driver')
        )
        
        # Optionally merge circuit metadata
        if circuits is not None and 'circuit_id' in df.columns:
            circuit_cols = ['circuit_id']
            if 'circuit_name' in circuits.columns:
                circuit_cols.append('circuit_name')
            if 'country' in circuits.columns:
                circuit_cols.append('country')
                
            df = pd.merge(
                df,
                circuits[circuit_cols],
                on='circuit_id',
                how='left',
                suffixes=('', '_circuit')
            )
        
        final_rows = len(df)
        self.preprocessing_stats['rows_after_merge'] = final_rows
        self.preprocessing_stats['rows_lost_in_merge'] = initial_rows - final_rows
        
        self.log(f"  Merged {initial_rows} results → {final_rows} rows")
        if initial_rows != final_rows:
            warnings.warn(f"Lost {initial_rows - final_rows} rows during merge!")
        
        return df
    
    def enforce_chronological_sorting(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 2: Enforce strict chronological sorting.
        
        THIS IS THE MOST IMPORTANT STEP. F1 is a time-series sport, and calculating
        rolling averages on unsorted data will cause catastrophic data leakage.
        
        Args:
            df: DataFrame to sort
            
        Returns:
            Chronologically sorted DataFrame
        """
        self.log("Step 2: Enforcing chronological sorting...")
        
        # Sort by year, then by race number, then by finishing position
        df_sorted = df.sort_values(
            by=['season', 'round', 'position'],
            ascending=[True, True, True]
        ).reset_index(drop=True)
        
        # Verify chronological integrity
        if 'date' in df_sorted.columns:
            date_monotonic = df_sorted.groupby(['season', 'round'])['date'].first().is_monotonic_increasing
            self.preprocessing_stats['date_monotonic'] = date_monotonic
            
            if not date_monotonic:
                warnings.warn("Date column is not monotonically increasing! Check for data issues.")
        
        self.log("  ✓ Data sorted by [season, round, position]")
        return df_sorted
    
    def clean_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 3.1: Clean the target variable (position).
        
        Drivers who crash or suffer mechanical failures often have '\\N' in the
        position column. We convert to numeric and handle DNFs appropriately.
        
        Args:
            df: DataFrame with position column
            
        Returns:
            DataFrame with cleaned position column
        """
        self.log("Step 3.1: Cleaning target variable (position)...")
        
        initial_rows = len(df)
        
        # Convert position to numeric, replacing '\\N' with NaN
        df['position'] = pd.to_numeric(df['position'], errors='coerce')
        
        # Count missing positions
        missing_positions = df['position'].isna().sum()
        self.preprocessing_stats['missing_positions'] = missing_positions
        
        # For DNFs, we could use positionOrder if available
        if 'positionOrder' in df.columns:
            df['positionOrder'] = pd.to_numeric(df['positionOrder'], errors='coerce')
            # Fill missing positions with positionOrder where available
            df['position'] = df['position'].fillna(df['positionOrder'])
        
        # Drop rows where we cannot determine a final finishing position
        df_cleaned = df.dropna(subset=['position'])
        
        final_rows = len(df_cleaned)
        rows_dropped = initial_rows - final_rows
        self.preprocessing_stats['rows_dropped_no_position'] = rows_dropped
        
        self.log(f"  Missing positions: {missing_positions}")
        self.log(f"  Rows dropped (no position): {rows_dropped}")
        self.log(f"  Remaining rows: {final_rows}")
        
        return df_cleaned
    
    def clean_starting_grid(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 3.2: Clean the starting grid position.
        
        Drivers who start from the pit lane are sometimes recorded as grid=0.
        This breaks correlation metrics, so we assign them to the last position
        on the grid for that specific race.
        
        Args:
            df: DataFrame with grid column
            
        Returns:
            DataFrame with cleaned grid column
        """
        self.log("Step 3.2: Cleaning starting grid positions...")
        
        # Convert grid to numeric
        df['grid'] = pd.to_numeric(df['grid'], errors='coerce')
        
        # Count pit lane starts
        pit_lane_starts = (df['grid'] == 0).sum()
        missing_grid = df['grid'].isna().sum()
        
        self.preprocessing_stats['pit_lane_starts'] = pit_lane_starts
        self.preprocessing_stats['missing_grid'] = missing_grid
        
        # For pit lane starters (0), assign them the last position on the grid for that race
        max_grid_per_race = df.groupby(['season', 'round'])['grid'].transform('max')
        df['grid'] = np.where(df['grid'] == 0, max_grid_per_race + 1, df['grid'])
        
        # Handle missing grid positions (assign to back of grid)
        df['grid'] = np.where(df['grid'].isna(), max_grid_per_race + 1, df['grid'])
        
        # Ensure grid is integer
        df['grid'] = df['grid'].astype(int)
        
        self.log(f"  Pit lane starts fixed: {pit_lane_starts}")
        self.log(f"  Missing grid positions fixed: {missing_grid}")
        
        return df
    
    def compute_driver_age(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 4: Compute driver age on race day.
        
        Calculates the driver's exact age at the time of each race using
        race date and driver date of birth.
        
        Args:
            df: DataFrame with date and dob columns
            
        Returns:
            DataFrame with driver_age_days and driver_age_years columns
        """
        self.log("Step 4: Computing driver ages...")
        
        # Convert dates to datetime objects
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df['dob'] = pd.to_datetime(df['dob'], errors='coerce')
        
        # Handle duplicate dob columns from multiple sources
        if 'driver_dob' in df.columns:
            df['driver_dob'] = pd.to_datetime(df['driver_dob'], errors='coerce')
            # Use driver_dob to fill missing dob values
            df['dob'] = df['dob'].fillna(df['driver_dob'])
        
        # Calculate age in days and years
        df['driver_age_days'] = (df['date'] - df['dob']).dt.days
        df['driver_age_years'] = df['driver_age_days'] / 365.25
        
        # Count drivers with missing age data
        missing_age = df['driver_age_years'].isna().sum()
        self.preprocessing_stats['missing_driver_age'] = missing_age
        
        if missing_age > 0:
            self.log(f"  Warning: {missing_age} rows have missing driver age data")
        else:
            self.log(f"  ✓ Driver ages computed for all rows")
        
        return df
    
    def categorize_dnf_status(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 5: Categorize DNF status codes.
        
        The status column contains detailed status strings (e.g., "Engine", "Collision",
        "Finished", "+1 Lap"). We group these into high-level categories to make them
        mathematically useful for reliability metrics.
        
        Categories:
        - Finished: Successfully completed race
        - Crash: Collision, accident, spun off
        - Mechanical: Engine, gearbox, hydraulics, electrical failures
        
        Args:
            df: DataFrame with status column
            
        Returns:
            DataFrame with status_category column
        """
        self.log("Step 5: Categorizing DNF statuses...")
        
        def categorize_status(status_string: str) -> str:
            """Categorize a status string into high-level groups."""
            status_lower = str(status_string).lower()
            
            if 'finished' in status_lower or 'lap' in status_lower:
                return 'Finished'
            elif any(keyword in status_lower for keyword in ['collision', 'accident', 'spun', 'crash']):
                return 'Crash'
            else:
                # Assume everything else is mechanical (Engine, Gearbox, Hydraulics, etc.)
                return 'Mechanical'
        
        df['status_category'] = df['status'].apply(categorize_status)
        
        # Compute category distribution
        status_dist = df['status_category'].value_counts().to_dict()
        self.preprocessing_stats['status_distribution'] = status_dist
        
        self.log(f"  Status categories: {status_dist}")
        
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 6: Strategic missing value handling.
        
        Tree-based models (XGBoost/LightGBM) handle missing data natively by learning
        which way to split when a value is NaN. We DO NOT aggressively impute data.
        
        Key principle: Leave NaN values when they carry information.
        - Lap times / Qualifying: If not set, leave as NaN (imputing with mean falsely
          suggests average pace)
        - Rolling averages: For debut races, driver_recent_form will be NaN (indicates rookie)
        
        Args:
            df: DataFrame with potential missing values
            
        Returns:
            DataFrame with strategically handled missing values
        """
        self.log("Step 6: Handling missing values strategically...")
        
        # Count missing values for key columns
        key_columns = ['grid', 'position', 'driver_age_years', 'constructor_id', 
                       'driver_id', 'circuit_id', 'season', 'round']
        
        missing_report = {}
        for col in key_columns:
            if col in df.columns:
                missing_count = df[col].isna().sum()
                if missing_count > 0:
                    missing_report[col] = missing_count
        
        self.preprocessing_stats['missing_values_report'] = missing_report
        
        if missing_report:
            self.log(f"  Missing values in key columns: {missing_report}")
        else:
            self.log("  ✓ No missing values in key columns")
        
        # DO NOT impute rolling averages - they will be computed in feature engineering
        # DO NOT impute qualifying times - leave as NaN (informative missingness)
        
        return df
    
    def drop_unnecessary_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 7: Drop unnecessary or redundant columns.
        
        Remove text-heavy or redundant columns that add noise to the ML pipeline.
        
        Args:
            df: DataFrame to clean
            
        Returns:
            DataFrame with unnecessary columns removed
        """
        self.log("Step 7: Dropping unnecessary columns...")
        
        # Columns to drop if they exist
        columns_to_drop = [
            'time_text',           # Text representation of finish time
            'position_text',       # Text representation (e.g., "R", "D")
            'fastest_lap',         # Text lap time
            'driver_code',         # 3-letter code (redundant with driver_id)
            'driver_dob',          # Duplicate of dob
            'url',                 # Web URLs
            'time',                # Race start time (not predictive)
        ]
        
        # Only drop columns that exist
        existing_cols_to_drop = [col for col in columns_to_drop if col in df.columns]
        
        if existing_cols_to_drop:
            df_cleaned = df.drop(columns=existing_cols_to_drop)
            self.log(f"  Dropped columns: {existing_cols_to_drop}")
        else:
            df_cleaned = df
            self.log("  No unnecessary columns to drop")
        
        self.preprocessing_stats['dropped_columns'] = existing_cols_to_drop
        
        return df_cleaned
    
    def validate_output(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Step 8: Final output validation.
        
        Assert critical conditions before proceeding to feature engineering:
        1. No NaNs in position (target variable)
        2. Chronological integrity (sorted by season, round)
        3. Correct data types for key columns
        
        Args:
            df: Final preprocessed DataFrame
            
        Returns:
            Tuple of (validation_passed, list_of_issues)
        """
        self.log("Step 8: Validating preprocessed data...")
        
        issues = []
        
        # Check 4: Required columns present (check this first)
        required_columns = ['season', 'round', 'driver_id', 'constructor_id', 
                          'circuit_id', 'grid', 'position']
        missing_required = [col for col in required_columns if col not in df.columns]
        if missing_required:
            issues.append(f"Missing required columns: {missing_required}")
            # If critical columns are missing, skip other checks
            self.preprocessing_stats['validation_passed'] = False
            self.preprocessing_stats['validation_issues'] = issues
            self.log("  ⚠ Validation FAILED:")
            for issue in issues:
                self.log(f"    - {issue}")
            return False, issues
        
        # Check 1: No NaNs in position
        position_nulls = df['position'].isna().sum()
        if position_nulls > 0:
            issues.append(f"Target variable 'position' has {position_nulls} NaN values")
        
        # Check 2: Chronological integrity
        is_sorted = (
            df['season'].is_monotonic_increasing or
            df.groupby('season')['round'].apply(lambda x: x.is_monotonic_increasing).all()
        )
        if not is_sorted:
            issues.append("Data is not properly sorted chronologically")
        
        # Check 3: Data types
        expected_types = {
            'position': (np.integer, np.floating),
            'grid': (np.integer, np.floating),
            'driver_age_years': (np.floating,),
            'season': (np.integer,),
            'round': (np.integer,),
        }
        
        for col, expected in expected_types.items():
            if col in df.columns:
                if not any(np.issubdtype(df[col].dtype, dtype) for dtype in expected):
                    issues.append(f"Column '{col}' has incorrect dtype: {df[col].dtype}")
        
        # Store validation results
        self.preprocessing_stats['validation_passed'] = len(issues) == 0
        self.preprocessing_stats['validation_issues'] = issues
        
        if issues:
            self.log("  ⚠ Validation FAILED:")
            for issue in issues:
                self.log(f"    - {issue}")
            return False, issues
        else:
            self.log("  ✓ All validation checks passed")
            return True, []
    
    def preprocess(
        self,
        results: pd.DataFrame,
        races: pd.DataFrame,
        drivers: pd.DataFrame,
        circuits: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Execute the complete preprocessing pipeline.
        
        This is the main entry point that runs all preprocessing steps in sequence.
        
        Args:
            results: Raw results DataFrame
            races: Races metadata DataFrame
            drivers: Drivers metadata DataFrame
            circuits: Optional circuits metadata DataFrame
            
        Returns:
            Fully preprocessed DataFrame ready for feature engineering
        """
        self.log("=" * 70)
        self.log("F1-Predict Data Preprocessing Pipeline")
        self.log("=" * 70)
        
        # Reset statistics
        self.preprocessing_stats = {}
        
        # Step 1: Merge contextual data
        df = self.merge_contextual_data(results, races, drivers, circuits)
        
        # Step 2: Chronological sorting (CRITICAL)
        df = self.enforce_chronological_sorting(df)
        
        # Step 3: Clean target and feature variables
        df = self.clean_target_variable(df)
        df = self.clean_starting_grid(df)
        
        # Step 4: Compute driver age
        df = self.compute_driver_age(df)
        
        # Step 5: Categorize DNF status
        df = self.categorize_dnf_status(df)
        
        # Step 6: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 7: Drop unnecessary columns
        df = self.drop_unnecessary_columns(df)
        
        # Step 8: Validate output
        validation_passed, issues = self.validate_output(df)
        
        self.log("=" * 70)
        self.log(f"Preprocessing Complete: {len(df)} rows ready for feature engineering")
        self.log("=" * 70)
        
        if not validation_passed:
            warnings.warn(f"Preprocessing validation failed with {len(issues)} issues!")
        
        return df
    
    def get_preprocessing_report(self) -> Dict[str, any]:
        """
        Get a detailed report of preprocessing statistics.
        
        Returns:
            Dictionary containing preprocessing metrics and statistics
        """
        return self.preprocessing_stats.copy()
    
    def print_preprocessing_report(self) -> None:
        """Print a formatted preprocessing report."""
        print("\n" + "=" * 70)
        print("PREPROCESSING REPORT")
        print("=" * 70)
        
        for key, value in self.preprocessing_stats.items():
            print(f"{key}: {value}")
        
        print("=" * 70)


def preprocess_f1_data(
    results_path: str,
    races_path: str,
    drivers_path: str,
    circuits_path: Optional[str] = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Convenience function to preprocess F1 data from CSV files.
    
    Args:
        results_path: Path to results.csv
        races_path: Path to races.csv
        drivers_path: Path to drivers.csv
        circuits_path: Optional path to circuits.csv
        verbose: Print progress messages
        
    Returns:
        Preprocessed DataFrame ready for feature engineering
        
    Example:
        >>> df = preprocess_f1_data(
        ...     'data/results.csv',
        ...     'data/races.csv',
        ...     'data/drivers.csv',
        ...     'data/circuits.csv'
        ... )
    """
    # Load raw CSV files
    results = pd.read_csv(results_path)
    races = pd.read_csv(races_path)
    drivers = pd.read_csv(drivers_path)
    circuits = pd.read_csv(circuits_path) if circuits_path else None
    
    # Create preprocessor and run pipeline
    preprocessor = DataPreprocessor(verbose=verbose)
    df_preprocessed = preprocessor.preprocess(results, races, drivers, circuits)
    
    return df_preprocessed
