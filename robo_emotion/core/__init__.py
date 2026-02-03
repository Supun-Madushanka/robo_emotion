"""Core abstractions and base classes for robo-emotion framework."""

from .emotion import Emotion, EmotionResult
from .base_detector import BaseDetector
from .base_generator import BaseResponseGenerator
from .base_output import BaseOutput

__all__ = [
    "Emotion",
    "EmotionResult",
    "BaseDetector",
    "BaseResponseGenerator",
    "BaseOutput",
]
