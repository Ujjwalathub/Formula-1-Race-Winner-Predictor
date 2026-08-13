"""Service layer for model loading and inference."""

from .model_runner import ModelService, get_model_service

__all__ = ["ModelService", "get_model_service"]
