"""Base class for response generators."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from .emotion import Emotion


class BaseResponseGenerator(ABC):
    """Abstract base class for response generators.
    
    Response generators create text responses based on detected emotions.
    """
    
    def __init__(self, name: str = "generator"):
        """Initialize response generator.
        
        Args:
            name: Generator name for identification
        """
        self.name = name
        self._is_initialized = False
    
    @abstractmethod
    def generate_response(self, emotion: Emotion, context: Optional[Dict[str, Any]] = None) -> str:
        """Generate response based on emotion.
        
        Args:
            emotion: Detected emotion
            context: Additional context (conversation history, user profile, etc.)
            
        Returns:
            Generated response text
        """
        pass
    
    def validate(self) -> bool:
        """Validate that generator is ready to use.
        
        Returns:
            True if generator is ready, False otherwise
        """
        return self._is_initialized
    
    def initialize(self) -> bool:
        """Initialize generator resources.
        
        Returns:
            True if initialization successful, False otherwise
        """
        self._is_initialized = True
        return True
    
    def cleanup(self):
        """Clean up generator resources."""
        self._is_initialized = False
    
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
