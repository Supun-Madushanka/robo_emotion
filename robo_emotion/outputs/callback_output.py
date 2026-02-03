"""Callback-based output handler."""

from typing import Optional, Callable
from ..core import BaseOutput, Emotion


class CallbackOutput(BaseOutput):
    """Output handler that calls custom callback functions.
    
    Allows developers to implement custom output behavior
    (e.g., robot control, display updates, logging).
    """
    
    def __init__(
        self,
        callback: Callable[[str, Optional[Emotion]], None],
        name: str = "callback_output"
    ):
        """Initialize callback output handler.
        
        Args:
            callback: Function to call with (response, emotion)
            name: Output handler name
        """
        super().__init__(name)
        self.callback = callback
        
    def initialize(self) -> bool:
        """Initialize callback output."""
        if not callable(self.callback):
            print(f"[{self.name}] Error: callback is not callable")
            return False
        
        print(f"[{self.name}] Initialized")
        self._is_initialized = True
        return True
    
    def output(self, response: str, emotion: Optional[Emotion] = None):
        """Call the callback with response and emotion.
        
        Args:
            response: Response text
            emotion: Associated emotion
        """
        if not self._is_initialized:
            raise RuntimeError(f"{self.name} not initialized. Call initialize() first.")
        
        try:
            self.callback(response, emotion)
        except Exception as e:
            print(f"[{self.name}] Callback error: {e}")
    
    def cleanup(self):
        """Clean up resources."""
        self._is_initialized = False
