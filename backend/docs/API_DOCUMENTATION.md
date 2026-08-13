# F1-Predict FastAPI Backend Documentation

## Overview

The F1-Predict FastAPI backend provides a production-ready REST API for Formula 1 race predictions using an ensemble machine learning model (XGBoost + LightGBM) trained with expanding window cross-validation.

**Key Features:**
- ✅ Models loaded once at startup (no per-request loading)
- ✅ Automatic request validation via Pydantic
- ✅ Interactive API documentation (Swagger UI)
- ✅ CORS support for frontend integration
- ✅ Comprehensive error handling
- ✅ Health checks and monitoring

---

## Architecture

```
backend/
├── app/
│   ├── main.py              # Application entry point with lifespan management
│   ├── api/
│   │   └── predict.py       # Prediction endpoints
│   ├── core/
│   │   └── config.py        # Configuration and settings
│   ├── schemas/
│   │   └── f1_schema.py     # Pydantic validation models
│   └── services/
│       └── model_runner.py  # Model loading and inference
├── models/                  # Trained model artifacts (.joblib)
└── run_api.py              # Convenience startup script
```

### Design Principles

1. **Singleton Model Loading**: Models are loaded ONCE at startup via lifespan events, not per request
2. **Separation of Concerns**: Routing, validation, and inference are separated into distinct modules
3. **Type Safety**: Pydantic ensures all incoming data matches expected types before reaching the model
4. **Dependency Injection**: FastAPI's DI system manages model service lifecycle
5. **Comprehensive Validation**: Multi-level validation (Pydantic + custom validators)

---

## Starting the Server

### Option 1: Using the Run Script (Recommended)

```bash
# Basic startup
python run_api.py

# Development mode with auto-reload
python run_api.py --reload

# Custom port
python run_api.py --port 9000

# Production with multiple workers
python run_api.py --workers 4 --log-level warning
```

### Option 2: Using Uvicorn Directly

```bash
# Development
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Option 3: Using Docker (if Dockerfile exists)

```bash
docker build -t f1-predict-api .
docker run -p 8000:8000 f1-predict-api
```

---

## API Endpoints

### Base URL

```
http://localhost:8000
```

### API Version Prefix

All versioned endpoints use:
```
/api/v1
```

---

## Endpoints Reference

### 1. Root Endpoint

**GET /** → Redirects to `/docs`

### 2. Health Check (Simple)

**GET /health**

Simple health check without dependencies.

**Response:**
```json
{
  "status": "healthy",
  "service": "F1-Predict API",
  "version": "1.0.0"
}
```

### 3. Health Check (Detailed)

**GET /api/v1/predict/health**

Detailed health check including model loading status.

**Response:**
```json
{
  "status": "healthy",
  "service": "F1-Predict API",
  "version": "1.0.0",
  "models_loaded": true,
  "timestamp": "2024-03-02T14:30:00"
}
```

**Status Codes:**
- `200`: Service is healthy
- `503`: Models not loaded or service unhealthy

### 4. Model Information

**GET /api/v1/predict/model-info**

Get model metadata and performance metrics.

**Response:**
```json
{
  "model_version": "1.0.0",
  "training_date": "2024-03-01T12:00:00",
  "cv_results": {
    "mae_mean": 4.9449,
    "mae_std": 0.9630,
    "r2_mean": 0.1681,
    "r2_std": 0.1214
  },
  "test_performance": {
    "mae": 3.3268,
    "r2": 0.3337,
    "samples": 1530
  },
  "features": [
    "driver_id",
    "constructor_id",
    "circuit_id",
    "grid",
    "driver_rolling_pos_5",
    ...
  ]
}
```

**Status Codes:**
- `200`: Success
- `503`: Models not loaded

### 5. Predict Race (Main Endpoint)

**POST /api/v1/predict/race**

Generate predictions for a full F1 race grid.

**Request Body:**
```json
{
  "season": 2024,
  "round_num": 1,
  "circuit_id": "bahrain",
  "drivers": [
    {
      "driver_id": "verstappen",
      "constructor_id": "red_bull",
      "circuit_id": "bahrain",
      "grid": 1,
      "driver_rolling_pos_5": 1.2,
      "driver_rolling_pts_5": 24.8,
      "constructor_rolling_pos_5": 1.4,
      "constructor_rolling_pts_5": 22.6,
      "driver_dnf_rate_10": 0.05,
      "constructor_dnf_rate_10": 0.03,
      "circuit_grid_pos_corr": 0.72,
      "q1_best_gap": -0.523
    }
    // ... 19 more drivers (exactly 20 required)
  ]
}
```

**Required Fields per Driver:**

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `driver_id` | string | - | Unique driver identifier |
| `constructor_id` | string | - | Team/constructor identifier |
| `circuit_id` | string | - | Circuit identifier |
| `grid` | integer | 1-20 | Starting grid position |
| `driver_rolling_pos_5` | float | - | Driver's avg finish (last 5 races) |
| `driver_rolling_pts_5` | float | - | Driver's avg points (last 5 races) |
| `constructor_rolling_pos_5` | float | - | Constructor's avg finish (last 5 races) |
| `constructor_rolling_pts_5` | float | - | Constructor's avg points (last 5 races) |
| `driver_dnf_rate_10` | float | 0.0-1.0 | Driver's DNF rate (last 10 races) |
| `constructor_dnf_rate_10` | float | 0.0-1.0 | Constructor's DNF rate (last 10 races) |
| `circuit_grid_pos_corr` | float | -1.0-1.0 | Circuit's grid-to-finish correlation |
| `q1_best_gap` | float | - | Gap to Q1 best time (seconds) |

**Response:**
```json
{
  "season": 2024,
  "round_num": 1,
  "circuit_id": "bahrain",
  "timestamp": "2024-03-02T14:30:00",
  "predictions": [
    {
      "driver_id": "verstappen",
      "constructor_id": "red_bull",
      "grid": 1,
      "predicted_position": 1,
      "predicted_continuous": 1.23,
      "confidence": null
    },
    {
      "driver_id": "perez",
      "constructor_id": "red_bull",
      "grid": 2,
      "predicted_position": 2,
      "predicted_continuous": 2.15,
      "confidence": null
    }
    // ... 18 more drivers, sorted by predicted_position
  ],
  "metadata": {
    "model_version": "1.0.0",
    "prediction_method": "XGBoost + LightGBM Ensemble",
    "cv_mae_mean": 4.9449,
    "cv_r2_mean": 0.1681,
    "test_mae": 3.3268,
    "test_r2": 0.3337
  }
}
```

**Status Codes:**
- `200`: Success
- `400`: Invalid request data (wrong driver count, missing features, etc.)
- `422`: Validation error (invalid field values)
- `503`: Models not loaded
- `500`: Internal prediction error

**Validation Rules:**
1. Exactly 20 drivers required
2. No duplicate driver IDs
3. No duplicate grid positions
4. All grid positions must be 1-20
5. All required features must be present
6. Numeric features must be in valid ranges

---

## Interactive API Documentation

FastAPI automatically generates interactive API documentation:

### Swagger UI (Recommended)
```
http://localhost:8000/docs
```

Features:
- Try out endpoints directly in the browser
- See request/response schemas
- Validate inputs before sending
- Copy cURL commands

### ReDoc (Alternative)
```
http://localhost:8000/redoc
```

Features:
- Clean, organized documentation
- Better for reading/sharing
- Downloadable as single HTML file

### OpenAPI Schema
```
http://localhost:8000/openapi.json
```

Raw OpenAPI 3.0 specification for code generation.

---

## Error Handling

### Error Response Format

All errors follow a consistent format:

```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common Error Codes

| Code | Meaning | Common Causes |
|------|---------|---------------|
| 400 | Bad Request | Missing features, wrong driver count, invalid data format |
| 422 | Validation Error | Field values out of range, wrong types |
| 500 | Internal Server Error | Model prediction failure, unexpected error |
| 503 | Service Unavailable | Models not loaded yet (wait for startup) |

### Example Error Response

```json
{
  "detail": "Invalid input data: Missing required features: {'q1_best_gap'}"
}
```

---

## Usage Examples

### Python (using `requests`)

```python
import requests

# Prepare request
url = "http://localhost:8000/api/v1/predict/race"
payload = {
    "season": 2024,
    "round_num": 1,
    "circuit_id": "bahrain",
    "drivers": [
        {
            "driver_id": "verstappen",
            "constructor_id": "red_bull",
            "circuit_id": "bahrain",
            "grid": 1,
            "driver_rolling_pos_5": 1.2,
            "driver_rolling_pts_5": 24.8,
            "constructor_rolling_pos_5": 1.4,
            "constructor_rolling_pts_5": 22.6,
            "driver_dnf_rate_10": 0.05,
            "constructor_dnf_rate_10": 0.03,
            "circuit_grid_pos_corr": 0.72,
            "q1_best_gap": -0.523
        }
        # ... 19 more drivers
    ]
}

# Make request
response = requests.post(url, json=payload)

if response.status_code == 200:
    predictions = response.json()
    for pred in predictions["predictions"]:
        print(f"P{pred['predicted_position']}: {pred['driver_id']}")
else:
    print(f"Error: {response.json()['detail']}")
```

### cURL

```bash
curl -X POST "http://localhost:8000/api/v1/predict/race" \
  -H "Content-Type: application/json" \
  -d '{
    "season": 2024,
    "round_num": 1,
    "circuit_id": "bahrain",
    "drivers": [ ... ]
  }'
```

### JavaScript (Fetch API)

```javascript
const response = await fetch('http://localhost:8000/api/v1/predict/race', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    season: 2024,
    round_num: 1,
    circuit_id: 'bahrain',
    drivers: [ /* 20 drivers */ ]
  })
});

const predictions = await response.json();
console.log(predictions);
```

---

## Performance Considerations

### Model Loading

- Models are loaded **once** at startup
- Loading takes ~1-2 seconds
- Models stay in memory for the lifetime of the server
- No per-request model loading overhead

### Prediction Latency

- Single prediction: ~50-100ms
- Batch of 20 drivers: ~50-100ms (same, no penalty)
- Preprocessing: ~10ms
- Model inference: ~40ms
- Response formatting: ~5ms

### Scaling

**Horizontal Scaling (Recommended):**
```bash
# Run multiple worker processes
uvicorn app.main:app --workers 4
```

**Load Balancer:**
- Use Nginx or HAProxy in front of multiple API instances
- Each instance keeps models in memory
- No shared state needed

**Vertical Scaling:**
- More RAM allows caching more models/data
- More CPU cores improve multi-worker performance
- GPU not required (CPU inference is sufficient)

---

## Configuration

### Environment Variables

Create a `.env` file in the backend directory:

```env
# Application
APP_NAME="F1-Predict API"
DEBUG=false

# Server
HOST=0.0.0.0
PORT=8000

# CORS (adjust for production)
CORS_ORIGINS=["http://localhost:3000", "https://yourdomain.com"]

# Paths (optional, defaults auto-detected)
MODELS_DIR=/path/to/models
DATA_DIR=/path/to/data
```

### Programmatic Configuration

See `app/core/config.py` for all configuration options.

---

## Security Considerations

### Production Checklist

- [ ] Set `DEBUG=false` in production
- [ ] Configure `CORS_ORIGINS` to specific domains (not `["*"]`)
- [ ] Use HTTPS (reverse proxy with SSL/TLS)
- [ ] Implement rate limiting (e.g., via middleware)
- [ ] Add authentication if needed (API keys, OAuth)
- [ ] Monitor and log all requests
- [ ] Set up health check monitoring
- [ ] Use environment variables for secrets

### Rate Limiting

Consider adding rate limiting middleware:

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/api/v1/predict/race")
@limiter.limit("10/minute")  # 10 requests per minute
async def predict_race(...):
    ...
```

---

## Monitoring

### Health Check Endpoint

Use `/api/v1/predict/health` for:
- Load balancer health checks
- Kubernetes liveness/readiness probes
- Monitoring systems (Prometheus, DataDog, etc.)

### Logging

FastAPI logs to stdout by default. In production:

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("api.log"),
        logging.StreamHandler()
    ]
)
```

### Metrics

Consider adding Prometheus metrics:

```python
from prometheus_fastapi_instrumentator import Instrumentator

Instrumentator().instrument(app).expose(app)
```

---

## Troubleshooting

### Models Not Loading

**Error:** `FileNotFoundError: Missing required model artifacts`

**Solution:**
```bash
# Train the models first
python train.py

# Verify artifacts exist
ls models/
# Should see: ensemble_model.joblib, preprocessor.joblib, feature_pipeline.joblib, metadata.json
```

### Port Already in Use

**Error:** `Address already in use`

**Solution:**
```bash
# Use a different port
python run_api.py --port 9000

# Or kill the process using port 8000
# Windows: netstat -ano | findstr :8000
# Linux: lsof -ti:8000 | xargs kill
```

### Validation Errors

**Error:** `422 Unprocessable Entity`

**Cause:** Input data doesn't match schema

**Solution:**
- Check the interactive docs at `/docs`
- Verify all required fields are present
- Ensure field types and ranges are correct
- Use the example payload as a template

### Prediction Errors

**Error:** `500 Internal Server Error`

**Cause:** Model prediction failed

**Common Issues:**
- Missing features in input data
- Feature names don't match training
- Invalid feature values (NaN, Inf)

**Debug:**
```python
# Check model info endpoint
response = requests.get("http://localhost:8000/api/v1/predict/model-info")
print(response.json()["features"])  # See expected features
```

---

## Testing

### Manual Testing

Use the interactive docs at `http://localhost:8000/docs`

### Automated Testing

```bash
# Run API tests
pytest tests/test_api.py -v

# Test with coverage
pytest tests/test_api.py --cov=app --cov-report=html
```

### Load Testing

```bash
# Install locust
pip install locust

# Create locustfile.py
# Run load test
locust -f locustfile.py --host=http://localhost:8000
```

---

## Next Steps

1. **Frontend Integration:** Connect React/Vue/Angular frontend to `/api/v1/predict/race`
2. **Authentication:** Add API key or OAuth authentication
3. **Caching:** Cache predictions for identical requests
4. **Database:** Store predictions in PostgreSQL/MongoDB
5. **Async Processing:** Use Celery for long-running tasks
6. **Monitoring:** Add Prometheus + Grafana dashboards

---

## Support

- **API Docs:** `http://localhost:8000/docs`
- **Model Info:** `GET /api/v1/predict/model-info`
- **Health Check:** `GET /api/v1/predict/health`

For issues, check the server logs and ensure models are properly trained and loaded.
