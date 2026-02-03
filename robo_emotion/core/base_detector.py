"""Base class for emotion detectors."""

from abc import ABC, abstractmethod
from typing import Any, Optional
from .emotion import Emotion


class BaseDetector(ABC):
    """Abstract base class for emotion detectors.
    
    All emotion detectors (face, voice, multimodal) inherit from this class.
    """
    
    def __init__(self, name: str = "detector"):
        """Initialize detector.
        
        Args:
            name: Detector name for identification
        """
        self.name = name
        self._is_initialized = False
    
    @abstractmethod
    def detect(self, input_data: Any) -> Optional[Emotion]:
        """Detect emotion from input data.
        
        Args:
            input_data: Input data (image, audio, etc.)
            
        Returns:
            Emotion object if detected, None otherwise
        """
        pass
    
    def validate(self) -> bool:
        """Validate that detector is ready to use.
        
        Returns:
            True if detector is ready, False otherwise
        """
        return self._is_initialized
    
    def initialize(self) -> bool:
        """Initialize detector resources (models, etc.).
        
        Returns:
            True if initialization successful, False otherwise
        """
        self._is_initialized = True
        return True
    
    def cleanup(self):
        """Clean up detector resources."""
        self._is_initialized = False
    
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
