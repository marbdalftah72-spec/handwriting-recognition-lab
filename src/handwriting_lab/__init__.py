"""Handwriting Recognition Lab — dependency-free online handwriting toolkit."""

from .api import HandwritingLab
from .config import LabConfig
from .models import Dataset, Point, Prediction, Sample, Stroke
from .validation import ValidationError

__version__ = "1.0.0"
__all__ = ["HandwritingLab", "LabConfig", "Dataset", "Point", "Prediction",
           "Sample", "Stroke", "ValidationError", "__version__"]
