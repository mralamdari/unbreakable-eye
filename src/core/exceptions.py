"""
Custom exceptions for vision pipeline with proper error hierarchy.
Enables specific exception handling and better error diagnostics.
"""

from typing import Any


class VisionError(RuntimeError):
    """Base exception for all vision pipeline errors."""

    def __init__(self, message: str, context: dict[str, Any] | None = None):
        """
        Args:
            message: Error description
            context: Optional dict with additional context (model_path, cam_id, etc.)
        """
        super().__init__(message)
        self.message = message
        self.context = context or {}


class ModelLoadError(VisionError):
    """Raised when a model file cannot be loaded, is missing, or is corrupted."""


class ModelResolutionError(VisionError):
    """Raised when a model path cannot be resolved from MODEL_ID/MODEL_ARCH settings."""


class ModelDownloadError(VisionError):
    """Raised when a model download (GitHub, HuggingFace, Ultralytics) fails."""


class ModelConfigError(VisionError):
    """Raised when model configuration is invalid or incomplete."""


class PreprocessError(VisionError):
    """Raised when image preprocessing fails."""


class InferenceError(VisionError):
    """Raised when model inference fails."""


class PostprocessError(VisionError):
    """Raised when output postprocessing fails."""


class StreamError(VisionError):
    """Raised when RTSP stream cannot be opened or read."""


class SharedMemoryError(VisionError):
    """Raised when shared memory allocation or access fails."""


class DatabaseError(VisionError):
    """Raised when database operations fail."""


class ReIDError(VisionError):
    """Raised when Re-ID matching produces invalid results."""
