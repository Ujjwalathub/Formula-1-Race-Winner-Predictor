"""
Model Loading and Inference Service.

⚠️ CRITICAL: Models are loaded ONCE at startup and kept in memory.
Never load models inside endpoint functions - this will crash under load.
"""

import joblib
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

from app.core.config import settings


class ModelService:
    """
    Singleton service for managing ML model lifecycle.
    
    Handles:
    - Model loading at startup
    - In-memory model caching
    - Inference execution
    - Tie-breaking and ranking logic
    """
    
    _instance: Optional['ModelService'] = None
    _models: Dict[str, Any] = {}
    _metadata: Dict[str, Any] = {}
    _loaded: bool = False
    
    def __new__(cls):
        """Ensure only one instance exists (singleton pattern)."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def load_models(self) -> None:
        """
        Load all model artifacts into memory.
        
        This should be called ONCE during application startup via lifespan event.
        
        Raises:
            FileNotFoundError: If model artifacts are missing
            Exception: If models fail to load
        """
        if self._loaded:
            print("Models already loaded, skipping...")
            return
        
        print("=" * 80)
        print("F1-PREDICT MODEL LOADING".center(80))
        print("=" * 80)
        
        try:
            # Load ensemble model
            print(f"Loading ensemble model from: {settings.ENSEMBLE_MODEL_PATH}")
            self._models["ensemble"] = joblib.load(settings.ENSEMBLE_MODEL_PATH)
            print("  [OK] Ensemble model loaded")
            
            # Load preprocessor
            print(f"Loading preprocessor from: {settings.PREPROCESSOR_PATH}")
            self._models["preprocessor"] = joblib.load(settings.PREPROCESSOR_PATH)
            print("  [OK] Preprocessor loaded")
            
            # Load feature pipeline
            print(f"Loading feature pipeline from: {settings.FEATURE_PIPELINE_PATH}")
            self._models["feature_pipeline"] = joblib.load(settings.FEATURE_PIPELINE_PATH)
            print("  [OK] Feature pipeline loaded")
            
            # Load metadata
            if settings.METADATA_PATH.exists():
                print(f"Loading metadata from: {settings.METADATA_PATH}")
                with open(settings.METADATA_PATH, 'r') as f:
                    self._metadata = json.load(f)
                print("  [OK] Metadata loaded")
            else:
                print("  [WARN] Metadata file not found, continuing without it")
                self._metadata = {}
            
            self._loaded = True
            
            print("=" * 80)
            print("[OK] ALL MODELS LOADED SUCCESSFULLY".center(80))
            print("=" * 80)
            
            # Print model info
            if self._metadata:
                print("\nModel Information:")
                train_samples = self._metadata.get('train_samples', 'N/A')
                val_samples = self._metadata.get('val_samples', 'N/A')
                print(f"  Training samples: {train_samples if train_samples == 'N/A' else f'{train_samples:,}'}")
                print(f"  Validation samples: {val_samples if val_samples == 'N/A' else f'{val_samples:,}'}")
                print(f"  Validation MAE: {self._metadata.get('val_mae', 'N/A')}")
                print(f"  Validation R²: {self._metadata.get('val_r2', 'N/A')}")
                if 'cross_validation' in self._metadata:
                    cv = self._metadata['cross_validation']
                    print(f"  CV MAE: {cv.get('mae_mean', 'N/A')} ± {cv.get('mae_std', 'N/A')}")
                    print(f"  CV R²: {cv.get('r2_mean', 'N/A')} ± {cv.get('r2_std', 'N/A')}")
            print()
            
        except FileNotFoundError as e:
            print(f"\n[ERROR] Model files not found: {e}")
            print("Please run 'python train.py' to generate model artifacts.")
            raise
        except Exception as e:
            print(f"\n[ERROR] Error loading models: {e}")
            raise
    
    def unload_models(self) -> None:
        """Clear models from memory (called during shutdown)."""
        print("\nCleaning up models from memory...")
        self._models.clear()
        self._metadata.clear()
        self._loaded = False
        print("[OK] Models unloaded")
    
    def is_loaded(self) -> bool:
        """Check if models are loaded in memory."""
        return self._loaded and len(self._models) >= 2  # ensemble + preprocessor
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model metadata and performance metrics."""
        return {
            "loaded": self._loaded,
            "models": list(self._models.keys()),
            "metadata": self._metadata,
            "feature_count": len(settings.CATEGORICAL_FEATURES + settings.NUMERICAL_FEATURES),
            "categorical_features": settings.CATEGORICAL_FEATURES,
            "numerical_features": settings.NUMERICAL_FEATURES
        }
    
    def predict_race(
        self,
        drivers_data: List[Dict[str, Any]],
        season: int,
        round_num: int,
        circuit_id: str
    ) -> pd.DataFrame:
        """
        Generate race predictions for a full grid.
        
        Args:
            drivers_data: List of driver feature dictionaries
            season: Season year
            round_num: Round number
            circuit_id: Circuit identifier
            
        Returns:
            DataFrame with predictions sorted by finishing position
            
        Raises:
            RuntimeError: If models are not loaded
            ValueError: If input data is invalid
        """
        if not self.is_loaded():
            raise RuntimeError(
                "Models not loaded. Please ensure the application has started correctly."
            )
        
        try:
            # 1. Convert to DataFrame
            df = pd.DataFrame(drivers_data)
            
            # 2. Validate required features
            required_features = settings.CATEGORICAL_FEATURES + settings.NUMERICAL_FEATURES
            missing_features = set(required_features) - set(df.columns)
            if missing_features:
                raise ValueError(f"Missing required features: {missing_features}")
            
            # 3. Select and order features correctly
            X = df[required_features].copy()
            
            # 4. Preprocess features
            X_processed = self._models["preprocessor"].transform(X)
            
            # 5. Generate raw predictions
            raw_predictions = self._models["ensemble"].predict(X_processed)
            
            # 6. Apply tie-breaking logic using grid position
            # Small bias ensures ties are broken by starting position
            df['predicted_continuous'] = raw_predictions
            df['bias_pred'] = raw_predictions + (df['grid'] * settings.TIE_BREAKING_WEIGHT)
            
            # 7. Rank to get integer positions (1-20)
            df['predicted_position'] = df['bias_pred'].rank(method='min').astype(int)
            
            # 8. Sort by predicted position
            df = df.sort_values('predicted_position').reset_index(drop=True)
            
            # 9. Add metadata
            df['season'] = season
            df['round_num'] = round_num
            df['circuit_id'] = circuit_id
            df['prediction_timestamp'] = datetime.now().isoformat()
            
            return df
            
        except Exception as e:
            raise ValueError(f"Prediction failed: {str(e)}")
    
    def predict_with_confidence(
        self,
        drivers_data: List[Dict[str, Any]],
        season: int,
        round_num: int,
        circuit_id: str,
        n_bootstrap: int = 100
    ) -> pd.DataFrame:
        """
        Generate predictions with confidence intervals (optional advanced feature).
        
        Uses bootstrap resampling to estimate prediction uncertainty.
        
        Args:
            drivers_data: List of driver feature dictionaries
            season: Season year
            round_num: Round number
            circuit_id: Circuit identifier
            n_bootstrap: Number of bootstrap samples
            
        Returns:
            DataFrame with predictions and confidence intervals
        """
        # Get base prediction
        df = self.predict_race(drivers_data, season, round_num, circuit_id)
        
        # For now, return without confidence intervals
        # TODO: Implement bootstrap confidence intervals if needed
        df['confidence'] = 0.75  # Placeholder
        
        return df


# Global model service instance
_model_service: Optional[ModelService] = None


def get_model_service() -> ModelService:
    """
    Get or create the global model service instance.
    
    This is used for dependency injection in FastAPI endpoints.
    """
    global _model_service
    if _model_service is None:
        _model_service = ModelService()
    return _model_service
