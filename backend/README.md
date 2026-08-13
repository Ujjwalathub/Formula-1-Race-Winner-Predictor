# F1-Predict Backend Infrastructure

The **F1-Predict Backend** provides a complete machine learning pipeline, batch prediction CLI, and FastAPI REST microservice for Formula 1 race outcome finishing position predictions (1–20).

---

## 1. Modular Directory Structure

```
backend/
├── Dockerfile                  # Containerization specification
├── requirements.txt            # Production dependencies
├── train.py                    # CLI training entry point
├── predict.py                  # CLI single-race prediction entry point
├── f1_predictor.py             # PRD deliverable master execution pipeline
├── src/
│   ├── api/
│   │   ├── app.py              # FastAPI server & route handlers
│   │   └── __init__.py
│   ├── config.py               # Constants, paths, era weights, hyperparameters
│   ├── features/
│   │   ├── encoders.py         # OneHotEncoder & StandardScaler ColumnTransformer
│   │   ├── momentum.py         # Rolling 5-race driver & constructor momentum (shift 1)
│   │   ├── pipeline.py         # Chronological feature engineering orchestrator
│   │   ├── qualifying.py       # Qualifying timestring parser & q1_best_gap sandbagging proxy
│   │   ├── reliability.py      # Rolling 10-race mechanical failure DNF rates
│   │   └── volatility.py       # Circuit grid vs position Pearson correlation map
│   ├── inference/
│   │   ├── explainability.py   # Feature importance visualization generator
│   │   └── predict.py          # State reconstruction & 1-20 integer ranker
│   ├── ingestion/
│   │   ├── loader.py           # Relational CSV merger & schema validator
│   │   └── schema.py           # Field type & non-null integrity assertions
│   └── models/
│       ├── cross_validation.py # Expanding window time-series CV (prevents data leakage)
│       ├── ensemble.py         # VotingRegressor (XGBoost + LightGBM arithmetic mean)
│       ├── lightgbm_branch.py  # Branch B (leaf-wise growth, objective='mae')
│       ├── trainer.py          # Time-series fit & joblib artifact registry
│       ├── validation.py       # Chronological split & era sample weighting
│       └── xgboost_branch.py   # Branch A (level-wise growth, objective='reg:absoluteerror')
├── models/                     # Serialized .joblib artifacts & metadata.json
├── outputs/                    # submission_xgboost_final.csv & xgb_feature_importance.png
├── docs/                       # Technical documentation
│   └── TIME_SERIES_CROSS_VALIDATION.md  # CV methodology & data leakage prevention
└── tests/
    ├── test_api.py             # FastAPI REST endpoint integration tests
    ├── test_cross_validation.py # Expanding window CV & era split unit tests
    ├── test_features.py        # Feature engineering & leakage prevention unit tests
    ├── test_ingestion.py       # Schema validation & relational loader tests
    └── test_models.py          # Ensemble model & era weighting tests
```

---

## 2. Fast Execution Commands

### Run Full ML Prediction Pipeline & Benchmarks
```bash
python f1_predictor.py --season 2024 --round 1
```

### Train Model & Save Artifacts
```bash
# Default: Uses F1 historical era boundaries [1967, 1985, 2003]
python train.py

# Custom training cutoff year
python train.py --cutoff-year 2023

# Disable cross-validation for faster training
python train.py --no-cv

# Custom output directory
python train.py --output-dir ./custom_models
```

### Visualize Cross-Validation Strategy
```bash
# Generate expanding window CV diagram
python visualize_cv_strategy.py

# Show K-Fold vs Expanding Window comparison
python visualize_cv_strategy.py --comparison

# Save without displaying
python visualize_cv_strategy.py --output ./cv_diagram.png --no-show
```

### Predict Race Finishing Order (CLI)
```bash
python predict.py --season 2024 --round 1
```

### Run Pytest Test Suite
```bash
$env:PYTHONPATH="backend"; pytest backend/tests
```

### Start FastAPI REST Microservice
```bash
uvicorn src.api.app:app --reload --port 8000
```

---

## 3. Time-Series Cross-Validation Strategy

F1-Predict uses **Expanding Window Time-Series Cross-Validation** to prevent data leakage and validate model performance across F1 historical eras.

### Why Standard K-Fold is Forbidden

❌ **Standard K-Fold randomly shuffles data**, which creates look-ahead bias:
- Model trains on 2021 data
- Tests on 2018 data
- Rolling features (e.g., `driver_recent_form`) become invalid
- R² scores are artificially inflated

✅ **Expanding Window respects chronological order**:
- Training set expands on each fold
- Test set is always the immediate chronological future
- No future data leaks into training
- R² progression validates sport evolution learning

### F1 Historical Era Boundaries

```
Fold 1: Train [1950-1967] → Test [1968-1985]  (High DNF era, R² ~0.03-0.10)
Fold 2: Train [1950-1985] → Test [1986-2003]  (Transitional, R² ~0.13-0.20)
Fold 3: Train [1950-2003] → Test [2004-2021]  (Modern hybrid, R² ~0.30-0.40)
Final:  Train [1950-2022] → Test [2023-2026]  (Production holdout)
```

**Key Insight:** Increasing R² across folds proves the model is learning F1's reliability evolution without data leakage.

📖 **Full Documentation:** See [`docs/TIME_SERIES_CROSS_VALIDATION.md`](./docs/TIME_SERIES_CROSS_VALIDATION.md) for detailed methodology, mathematical formalization, and implementation guide.

---

## 4. REST API Endpoints

- `GET /health`: Health check endpoint. Returns `{"status": "healthy"}`.
- `POST /predict`: Generate 1-20 predicted finish positions.
  - **Request Body**: `{"season": 2024, "round_num": 1}`
  - **Response**: Array of predicted finish positions for all 20 drivers.
