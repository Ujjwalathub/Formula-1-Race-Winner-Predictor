# F1-Predict: Formula 1 Race Outcome Prediction

A full-stack machine learning application for predicting Formula 1 race finishing positions using ensemble methods (XGBoost + LightGBM).

## 🏎️ Project Overview

- **Backend**: FastAPI-based REST API serving ML model predictions
- **Frontend**: React + TanStack Router with glassmorphism UI
- **ML Model**: Dual-branch ensemble with time-series cross-validation
- **Features**: 50+ engineered features including momentum, reliability, and qualifying metrics

## 📁 Project Structure

```
Project/
├── backend/              # FastAPI backend
│   ├── app/             # Application code
│   │   ├── api/         # API endpoints
│   │   ├── core/        # Configuration
│   │   ├── schemas/     # Pydantic models
│   │   └── services/    # Model service
│   ├── models/          # Trained model artifacts
│   ├── src/             # Training pipeline
│   ├── tests/           # Unit tests
│   └── requirements.txt
├── frontend/            # React frontend
│   ├── src/
│   │   ├── components/  # UI components
│   │   ├── lib/         # API service & utilities
│   │   └── routes/      # Page routes
│   └── package.json
└── Data/               # Raw F1 datasets
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.9+** with pip
- **Node.js 18+** with npm or **Bun**
- Windows PowerShell (for Windows) or Bash (for Linux/Mac)

#### Backend

```powershell
cd backend

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows
# source .venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Train model (first time only)
python train.py

# Start API server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Backend will be available at:
- API: http://localhost:8000
- Docs: http://localhost:8000/docs

#### Frontend

```powershell
cd frontend

# Install dependencies
bun install  # or npm install

# Copy environment config
copy .env.example .env

# Start dev server
bun run dev  # or npm run dev
```

Frontend will be available at: http://localhost:3000

## ⚙️ Configuration

### Backend Configuration

Create `backend/.env` (optional, uses defaults if not provided):

```env
HOST=0.0.0.0
PORT=8000
DEBUG=False
CORS_ORIGINS=http://localhost:3000,http://localhost:5173
```

### Frontend Configuration

Edit `frontend/.env`:

```env
VITE_API_BASE_URL=http://localhost:8000
VITE_API_VERSION=v1
```

## 🧪 Training the Model

The model needs to be trained before the API can serve predictions:

```powershell
cd backend
python train.py
```

This will:
1. Load and preprocess F1 historical data
2. Engineer 50+ features
3. Perform time-series cross-validation
4. Train XGBoost and LightGBM models
5. Create an ensemble via VotingRegressor
6. Save model artifacts to `backend/models/`

**Training outputs:**
- `ensemble_model.joblib` - Trained ensemble model
- `preprocessor.joblib` - Feature preprocessor
- `feature_pipeline.joblib` - Feature engineering pipeline
- `metadata.json` - Model performance metrics

## 📡 API Documentation

Once the backend is running, visit:

- **Interactive API Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Key Endpoints

- `GET /api/v1/predict/health` - Health check and model status
- `GET /api/v1/predict/model-info` - Model metadata and performance
- `POST /api/v1/predict/race` - Predict race finishing order

### Example API Call

```bash
curl -X POST "http://localhost:8000/api/v1/predict/race" \
  -H "Content-Type: application/json" \
  -d '{
    "season": 2024,
    "round_num": 8,
    "circuit_id": "monaco",
    "drivers": [...]
  }'
```

## 🎨 Frontend Features

- **Glassmorphism UI** - Modern, translucent interface design
- **Real-time Backend Status** - Connection indicator with health checks
- **Interactive Controls** - Season and round selection
- **Podium Showcase** - Top 3 predicted finishers
- **Leaderboard** - Full grid predictions (P1-P20)
- **Circuit Volatility** - Track chaos metrics
- **DNF Risk Gauges** - Reliability indicators
- **SHAP Feature Importance** - Model explainability
- **Driver Momentum Charts** - Rolling performance trends
- **CSV Export** - Download predictions

## 🔧 Development

### Backend Development

```powershell
cd backend

# Run tests
pytest

# Run with auto-reload
python -m uvicorn app.main:app --reload

# Check feature generation
python check_features.py
```

### Frontend Development

```powershell
cd frontend

# Run dev server
bun run dev

# Build for production
bun run build

# Preview production build
bun run preview

# Lint code
bun run lint

# Format code
bun run format
```

## 🐛 Troubleshooting

### CORS Errors

If you see CORS errors in the browser console:

1. Check that backend is running on port 8000
2. Verify `CORS_ORIGINS` in `backend/app/core/config.py` includes your frontend URL
3. Clear browser cache and reload

### Model Files Not Found

If the API fails to start with "Model files not found":

```powershell
cd backend
python train.py
```

Wait for training to complete, then restart the API.

### Frontend Can't Connect to Backend

1. Verify backend is running: http://localhost:8000/health
2. Check `VITE_API_BASE_URL` in `frontend/.env`
3. Restart frontend dev server after changing `.env`

### Port Already in Use

If port 8000 or 3000 is already in use:

**Backend:**
```powershell
# Change port in backend/.env or run:
python -m uvicorn app.main:app --port 8001
```

**Frontend:**
```powershell
# Vite will auto-select next available port (5173, 5174, etc.)
bun run dev
```

## 📊 Model Performance

The ensemble model is evaluated using time-series cross-validation:

- **MAE (Mean Absolute Error)**: ~2.1 positions
- **R² Score**: ~0.68
- **Cross-validation**: 5-fold time-series split
- **Training samples**: ~10,000 race results
- **Features**: 50+ engineered features

See `backend/docs/` for detailed model documentation.

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please ensure:

1. Code follows existing style conventions
2. Tests pass: `pytest backend/tests`
3. Frontend builds without errors: `bun run build`

## 📚 Additional Documentation

- [API Documentation](backend/docs/API_DOCUMENTATION.md)
- [Time-Series Cross-Validation](backend/docs/TIME_SERIES_CROSS_VALIDATION.md)
- [Cross-Validation Quick Reference](backend/docs/CV_QUICK_REFERENCE.md)

## 🏁 Support

For issues or questions:

1. Check the troubleshooting section above
2. Review API documentation at http://localhost:8000/docs
3. Check browser console for detailed error messages
4. Verify both services are running and connected

---

**F1-Predict** · Dual-branch XGBoost + LightGBM ensemble · Powered by FastAPI + React
