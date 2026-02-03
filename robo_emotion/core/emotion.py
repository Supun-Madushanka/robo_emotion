"""Emotion data structures."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Any
import time


@dataclass
class Emotion:
    """Represents a detected emotion.
    
    Attributes:
        label: Emotion label (e.g., "happy", "sad")
        confidence: Confidence score (0.0 to 1.0)
        modality: Detection modality ("face", "voice", "multimodal")
        probabilities: Probability distribution over all emotions
        timestamp: Unix timestamp when detected
        metadata: Additional metadata (e.g., face bbox, audio features)
    """
    label: str
    confidence: float
    modality: str
    probabilities: Dict[str, float]
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __str__(self) -> str:
        return f"Emotion(label='{self.label}', confidence={self.confidence:.2f}, modality='{self.modality}')"
    
    def __repr__(self) -> str:
        return self.__str__()


@dataclass
class EmotionResult:
    """Result from emotion detection pipeline.
    
    Attributes:
        emotion: Detected emotion
        response: Generated response text
        success: Whether detection was successful
        error: Error message if failed
    """
    emotion: Optional[Emotion] = None
    response: Optional[str] = None
    success: bool = True
    error: Optional[str] = None
