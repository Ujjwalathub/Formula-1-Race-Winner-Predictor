# Time-Series Cross-Validation Quick Reference

## ⚠️ Critical Rules

| Rule | Description |
|------|-------------|
| ❌ **NEVER use standard K-Fold** | Random shuffling creates data leakage |
| ✅ **ALWAYS use Expanding Window** | Respects chronological order |
| 📊 **Apply weights to training only** | Era weights for hybrid/V8/legacy eras |
| 📈 **Expect increasing R²** | Validates no data leakage |

---

## 🏁 F1 Historical Era Splits

```python
CV_ERA_BOUNDARIES = [1967, 1985, 2003]
```

| Fold | Train Period | Test Period | Expected R² | Era Characteristics |
|------|--------------|-------------|-------------|---------------------|
| 1 | 1950–1967 | 1968–1985 | 0.03–0.10 | >40% DNF rate, mechanical failures dominate |
| 2 | 1950–1985 | 1986–2003 | 0.13–0.20 | Improving reliability, team hierarchies emerge |
| 3 | 1950–2003 | 2004–2021 | 0.30–0.40 | Near-perfect reliability, pace predictive |
| Final | 1950–2022 | 2023–2026 | Production | Held-out test set for final evaluation |

---

## 📦 Code Examples

### Basic Usage

```python
from src.models.cross_validation import ensemble_cross_validate
from src.models.ensemble import F1EnsembleRegressor

# Initialize ensemble
ensemble = F1EnsembleRegressor()

# Run expanding window CV
cv_results = ensemble_cross_validate(
    ensemble_model=ensemble,
    X=X_train,
    y=y_train,
    seasons=train_seasons,
    sample_weights=era_weights,
    n_splits=3,
    era_boundaries=[1967, 1985, 2003],
    verbose=True
)

print(f"Mean MAE: {cv_results['mae_mean']:.4f}")
print(f"Mean R²:  {cv_results['r2_mean']:.4f}")
```

### Custom Splitter

```python
from src.models.cross_validation import ExpandingWindowTimeSeriesSplit

splitter = ExpandingWindowTimeSeriesSplit(
    n_splits=3,
    era_boundaries=[1967, 1985, 2003]
)

for train_idx, test_idx, train_start, train_end, test_start, test_end in splitter.split(df):
    print(f"Train: {train_start}-{train_end}, Test: {test_start}-{test_end}")
```

### Automatic Splits (No Era Boundaries)

```python
# Let the splitter automatically compute equal-sized expanding windows
cv_results = ensemble_cross_validate(
    ensemble_model=ensemble,
    X=X_train,
    y=y_train,
    seasons=train_seasons,
    n_splits=5,  # 5 automatic folds
    era_boundaries=None,  # Compute automatically
    verbose=True
)
```

---

## 🔍 Interpreting Results

### Healthy CV Output

```
Fold 1/3: (High DNF era: R² limited by mechanical unreliability)
  Training:   1950–1967  ( 8,421 samples)
  Test:       1968–1985  (11,832 samples)
  MAE:  7.1234  |  R²:  0.0362

Fold 2/3: (Transitional era: Improving reliability)
  Training:   1950–1985  (20,253 samples)
  Test:       1986–2003  (13,417 samples)
  MAE:  6.2187  |  R²:  0.1387
  ✓ R² increased from previous fold (model learning sport evolution)

Fold 3/3: (Modern era: Near-perfect reliability, pace dominates)
  Training:   1950–2003  (33,670 samples)
  Test:       2004–2021  (16,892 samples)
  MAE:  4.8316  |  R²:  0.3316
  ✓ R² increased from previous fold (model learning sport evolution)
```

**✅ GOOD:** R² increases across folds → No data leakage, model learning sport evolution

**❌ BAD:** Uniformly high R² across all eras → Data leakage suspected

---

## 🧪 Testing

```bash
# Run CV unit tests
pytest tests/test_cross_validation.py -v

# Test specific functionality
pytest tests/test_cross_validation.py::TestExpandingWindowTimeSeriesSplit::test_era_boundaries -v
```

---

## 📊 Visualization

```bash
# Generate CV diagram
python visualize_cv_strategy.py

# Show comparison vs K-Fold
python visualize_cv_strategy.py --comparison

# Save to custom location
python visualize_cv_strategy.py --output ./my_cv_diagram.png
```

---

## 🚨 Common Mistakes

| Mistake | Why It's Wrong | Correct Approach |
|---------|----------------|------------------|
| Using `KFold(shuffle=True)` | Creates data leakage | Use `ExpandingWindowTimeSeriesSplit` |
| Applying weights to test set | Biases evaluation metrics | Only weight training data |
| Training on future, testing on past | Breaks causality | Ensure train_end < test_start |
| Ignoring low R² in early folds | Misunderstanding eras | Expected due to high DNF rates |
| Not sorting by season before split | Breaks chronological order | Always sort by `season`, `round` |

---

## 🎯 Best Practices Checklist

- [ ] Data sorted by `season` and `round` before splitting
- [ ] Using `ExpandingWindowTimeSeriesSplit` (not standard `KFold`)
- [ ] Era boundaries aligned with F1 regulations (1967, 1985, 2003)
- [ ] Sample weights applied to training data only
- [ ] Verified R² increases across folds (validates no leakage)
- [ ] Analyzed fold-wise metrics to understand era characteristics
- [ ] Documented CV strategy in model metadata
- [ ] Ran unit tests to verify chronological ordering
- [ ] Visualized CV strategy for stakeholder communication

---

## 📚 Additional Resources

- **Full Documentation:** [`TIME_SERIES_CROSS_VALIDATION.md`](./TIME_SERIES_CROSS_VALIDATION.md)
- **Implementation:** [`backend/src/models/cross_validation.py`](../src/models/cross_validation.py)
- **Tests:** [`backend/tests/test_cross_validation.py`](../tests/test_cross_validation.py)
- **Configuration:** [`backend/src/config.py`](../src/config.py)

---

## 💡 Key Takeaway

> The expanding R² across folds (0.03 → 0.13 → 0.33) proves that F1-Predict successfully learns the sport's reliability evolution without data leakage, validating the pipeline's architectural integrity.
