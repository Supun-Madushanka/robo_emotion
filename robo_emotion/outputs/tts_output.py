"""Text-to-speech output handler."""

from typing import Optional
from ..core import BaseOutput, Emotion
from ..integrations.tts import Pyttsx3TTS


class TTSOutput(BaseOutput):
    """Output handler that speaks responses using text-to-speech.
    
    Currently supports pyttsx3 for cross-platform TTS.
    """
    
    def __init__(
        self,
        engine: str = "pyttsx3",
        rate: int = 170,
        volume: float = 1.0,
        name: str = "tts_output"
    ):
        """Initialize TTS output handler.
        
        Args:
            engine: TTS engine ("pyttsx3")
            rate: Speech rate (words per minute)
            volume: Volume (0.0 to 1.0)
            name: Output handler name
        """
        super().__init__(name)
        self.engine_type = engine
        self.rate = rate
        self.volume = volume
        self.tts = None
        
    def initialize(self) -> bool:
        """Initialize TTS engine."""
        try:
            if self.engine_type == "pyttsx3":
                self.tts = Pyttsx3TTS(rate=self.rate, volume=self.volume)
                print(f"[{self.name}] Initialized pyttsx3 TTS engine")
            else:
                raise ValueError(f"Unsupported TTS engine: {self.engine_type}")
            
            self._is_initialized = True
            return True
            
        except Exception as e:
            print(f"[{self.name}] Initialization failed: {e}")
            return False
    
    def output(self, response: str, emotion: Optional[Emotion] = None):
        """Speak the response.
        
        Args:
            response: Text to speak
            emotion: Associated emotion (can be used for prosody)
        """
        if not self._is_initialized:
            raise RuntimeError(f"{self.name} not initialized. Call initialize() first.")
        
        if not response:
            return
        
        # TODO: In future, adjust prosody based on emotion
        # For now, just speak the text
        self.tts.speak_async(response)
    
    def is_speaking(self) -> bool:
        """Check if TTS is currently speaking.
        
        Returns:
            True if speaking, False otherwise
        """
        if self.tts:
            return self.tts.speaking_event.is_set()
        return False
    
    def cleanup(self):
        """Clean up TTS resources."""
        if self.tts:
            try:
                if hasattr(self.tts, 'stop'):
                    self.tts.stop()
            except Exception:
                pass
        self.tts = None
        self._is_initialized = False
