"""Console/logging output handler."""

from typing import Optional
from datetime import datetime
from ..core import BaseOutput, Emotion


class ConsoleOutput(BaseOutput):
    """Output handler that prints responses to console.
    
    Useful for debugging and logging.
    """
    
    def __init__(
        self,
        verbose: bool = True,
        show_emotion: bool = True,
        show_timestamp: bool = True,
        name: str = "console_output"
    ):
        """Initialize console output handler.
        
        Args:
            verbose: Whether to show detailed information
            show_emotion: Whether to display emotion info
            show_timestamp: Whether to display timestamps
            name: Output handler name
        """
        super().__init__(name)
        self.verbose = verbose
        self.show_emotion = show_emotion
        self.show_timestamp = show_timestamp
        
    def initialize(self) -> bool:
        """Initialize console output (nothing to do)."""
        print(f"[{self.name}] Initialized")
        self._is_initialized = True
        return True
    
    def output(self, response: str, emotion: Optional[Emotion] = None):
        """Print response to console.
        
        Args:
            response: Response text
            emotion: Associated emotion
        """
        if not self._is_initialized:
            raise RuntimeError(f"{self.name} not initialized. Call initialize() first.")
        
        # Print robot response in the format user wants
        print(f"\n[ROBOT]: {response}\n")
        
        # Verbose details
        if self.verbose and emotion:
            print(f"  └─ Modality: {emotion.modality}")
            print(f"  └─ Probabilities: {emotion.probabilities}")
    
    def cleanup(self):
        """Clean up resources."""
        self._is_initialized = False
