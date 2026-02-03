"""Base class for output handlers."""

from abc import ABC, abstractmethod
from typing import Optional
from .emotion import Emotion


class BaseOutput(ABC):
    """Abstract base class for output handlers.
    
    Output handlers handle responses (speak, display, log, robot control, etc.).
    """
    
    def __init__(self, name: str = "output"):
        """Initialize output handler.
        
        Args:
            name: Output handler name for identification
        """
        self.name = name
        self._is_initialized = False
    
    @abstractmethod
    def output(self, response: str, emotion: Optional[Emotion] = None):
        """Handle output.
        
        Args:
            response: Response text to output
            emotion: Associated emotion (optional)
        """
        pass
    
    def validate(self) -> bool:
        """Validate that output handler is ready to use.
        
        Returns:
            True if handler is ready, False otherwise
        """
        return self._is_initialized
    
    def initialize(self) -> bool:
        """Initialize output handler resources.
        
        Returns:
            True if initialization successful, False otherwise
        """
        self._is_initialized = True
        return True
    
    def cleanup(self):
        """Clean up output handler resources."""
        self._is_initialized = False
    
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
