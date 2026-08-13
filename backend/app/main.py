"""
F1-Predict FastAPI Application Entry Point.

⚠️ CRITICAL: Models are loaded ONCE at startup via lifespan events.
Never load models inside endpoint functions - this will crash under load.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.core.config import settings, validate_model_artifacts
from app.services.model_runner import get_model_service
from app.api import predict_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for application startup and shutdown.
    
    Startup:
    - Validates model artifacts exist
    - Loads models into memory (ONCE)
    
    Shutdown:
    - Cleans up models from memory
    """
    # --- STARTUP ---
    print("\n" + "=" * 80)
    print("F1-PREDICT API STARTUP".center(80))
    print("=" * 80)
    
    try:
        # Validate artifacts
        print("\nValidating model artifacts...")
        validation = validate_model_artifacts()
        print("[OK] All required artifacts found")
        
        # Load models into memory
        model_service = get_model_service()
        model_service.load_models()
        
        print("\n" + "=" * 80)
        print("[OK] API READY TO SERVE PREDICTIONS".center(80))
        print("=" * 80)
        print(f"\nAPI Documentation: http://{settings.HOST}:{settings.PORT}/docs")
        print(f"Health Check: http://{settings.HOST}:{settings.PORT}/api/v1/predict/health")
        print()
        
    except Exception as e:
        print(f"\n[ERROR] STARTUP FAILED: {e}")
        print("\nPlease run 'python train.py' to generate model artifacts.")
        raise
    
    # Application runs here
    yield
    
    # --- SHUTDOWN ---
    print("\n" + "=" * 80)
    print("F1-PREDICT API SHUTDOWN".center(80))
    print("=" * 80)
    
    # Cleanup models
    model_service = get_model_service()
    model_service.unload_models()
    
    print("[OK] Shutdown complete")
    print("=" * 80 + "\n")


# Initialize FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_origin_regex=settings.CORS_ORIGIN_REGEX,
    allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
    allow_methods=settings.CORS_ALLOW_METHODS,
    allow_headers=settings.CORS_ALLOW_HEADERS,
)

# Include API routers
app.include_router(
    predict_router,
    prefix=settings.API_V1_PREFIX
)


@app.get("/", include_in_schema=False)
async def root():
    """Redirect root to API documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["health"])
async def health_check():
    """Simple health check endpoint (no dependencies)."""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )
