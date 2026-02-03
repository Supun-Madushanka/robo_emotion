"""LLM-based response generator."""

from typing import Dict, Any, Optional
from ..core import BaseResponseGenerator, Emotion
from ..integrations.llm import OllamaClient


class LLMGenerator(BaseResponseGenerator):
    """Generate responses using Large Language Models.
    
    Currently supports Ollama for local LLM inference.
    """
    
    def __init__(
        self,
        provider: str = "ollama",
        model: str = "gemma3:1b",
        url: str = "http://localhost:11434/api/generate",
        timeout: int = 120,
        name: str = "llm_generator"
    ):
        """Initialize LLM response generator.
        
        Args:
            provider: LLM provider ("ollama")
            model: Model name
            url: API endpoint URL
            timeout: Request timeout in seconds
            name: Generator name
        """
        super().__init__(name)
        self.provider = provider
        self.model = model
        self.url = url
        self.timeout = timeout
        self.client = None
        
    def initialize(self) -> bool:
        """Initialize LLM client."""
        try:
            if self.provider == "ollama":
                self.client = OllamaClient(self.url, self.model, self.timeout)
                print(f"[{self.name}] Initialized Ollama client (model: {self.model})")
            else:
                raise ValueError(f"Unsupported LLM provider: {self.provider}")
            
            self._is_initialized = True
            return True
            
        except Exception as e:
            print(f"[{self.name}] Initialization failed: {e}")
            return False
    
    def generate_response(
        self,
        emotion: Emotion,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate response using LLM.
        
        Args:
            emotion: Detected emotion
            context: Additional context (conversation history, etc.)
            
        Returns:
            Generated response text
        """
        if not self._is_initialized:
            raise RuntimeError(f"{self.name} not initialized. Call initialize() first.")
        
        # Build prompt
        prompt = self._build_prompt(emotion, context)
        
        # Generate response
        try:
            response = self.client.generate(prompt)
            return response.strip()
        except Exception as e:
            print(f"[{self.name}] Error generating response: {e}")
            # Fallback to simple response
            return self._fallback_response(emotion)
    
    def _build_prompt(self, emotion: Emotion, context: Optional[Dict[str, Any]]) -> str:
        """Build prompt for LLM.
        
        Args:
            emotion: Detected emotion
            context: Additional context
            
        Returns:
            Formatted prompt
        """
        emotion_text = emotion.label.capitalize()
        confidence = emotion.confidence
        
        # Get transcribed text if available
        transcription = ""
        if context and "transcription" in context:
            transcription = context["transcription"]
        
        # Build prompt
        if transcription:
            prompt = f"""You are a caring, empathetic robot assistant. The user just said: "{transcription}"

Based on their speech, they seem to be feeling {emotion_text} (confidence: {confidence:.2f}).

Respond naturally and appropriately to what they said, acknowledging their emotional state. Keep your response brief (1-2 sentences) and supportive."""
        else:
            prompt = f"""You are a caring, empathetic robot assistant. Based on the user's facial expression and tone of voice, they seem to be feeling {emotion_text} (confidence: {confidence:.2f}).

Respond warmly and appropriately to their emotional state. Keep your response brief (1-2 sentences) and supportive."""
        
        return prompt
    
    def _fallback_response(self, emotion: Emotion) -> str:
        """Simple fallback response when LLM fails.
        
        Args:
            emotion: Detected emotion
            
        Returns:
            Simple response string
        """
        if emotion.label == "happy":
            return "You seem happy today, that's wonderful!"
        elif emotion.label == "sad":
            return "You seem a bit down. I'm here for you."
        else:
            return f"I sense you're feeling {emotion.label}."
    
    def cleanup(self):
        """Clean up resources."""
        self.client = None
        self._is_initialized = False
