"""Base classes for input sources."""

from abc import ABC, abstractmethod
from typing import Optional, Any, Callable
import numpy as np


class BaseInputSource(ABC):
    """Abstract base class for input sources (camera, microphone, etc.)."""
    
    def __init__(self, name: str = "input_source"):
        """Initialize input source.
        
        Args:
            name: Source name for identification
        """
        self.name = name
        self._is_initialized = False
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the input source.
        
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def cleanup(self):
        """Clean up resources."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if source is available and working.
        
        Returns:
            True if source is available
        """
        pass


class BaseVideoSource(BaseInputSource):
    """Abstract base class for video sources."""
    
    @abstractmethod
    def read_frame(self) -> Optional[np.ndarray]:
        """Read a single frame.
        
        Returns:
            BGR frame as numpy array, or None if not available
        """
        pass
    
    @abstractmethod
    def get_properties(self) -> dict:
        """Get video source properties (width, height, fps, etc.).
        
        Returns:
            Dictionary of properties
        """
        pass


class BaseAudioSource(BaseInputSource):
    """Abstract base class for audio sources."""
    
    @abstractmethod
    def read_audio(self, duration: float) -> Optional[np.ndarray]:
        """Read audio data for specified duration.
        
        Args:
            duration: Duration in seconds
            
        Returns:
            Audio signal as numpy array, or None if not available
        """
        pass
    
    @abstractmethod
    def get_sample_rate(self) -> int:
        """Get audio sample rate.
        
        Returns:
            Sample rate in Hz
        """
        pass


class BaseVoiceActivityDetector(ABC):
    """Abstract base class for voice activity detection."""
    
    @abstractmethod
    def is_speech(self, audio: np.ndarray) -> bool:
        """Detect if audio contains speech.
        
        Args:
            audio: Audio signal
            
        Returns:
            True if speech detected, False otherwise
        """
        pass


class BaseDisplayHandler(ABC):
    """Abstract base class for display handlers."""
    
    @abstractmethod
    def show(self, frame: np.ndarray, metadata: dict) -> bool:
        """Display a frame with optional metadata.
        
        Args:
            frame: Image frame to display
            metadata: Additional information to display (bboxes, labels, etc.)
            
        Returns:
            True to continue, False to stop
        """
        pass
    
    @abstractmethod
    def cleanup(self):
        """Clean up display resources."""
        pass
