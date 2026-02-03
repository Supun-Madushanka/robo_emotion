"""Rule-based response generator."""

import random
from typing import Dict, Any, Optional
from ..core import BaseResponseGenerator, Emotion


class RuleBasedGenerator(BaseResponseGenerator):
    """Generate responses using simple rules.
    
    Fast, deterministic, and doesn't require external services.
    Good for fallback or simple use cases.
    """
    
    # Default response templates
    DEFAULT_RESPONSES = {
        "happy": [
            "You seem happy today, that's wonderful!",
            "I'm glad you're feeling good!",
            "You sound cheerful. Nice to see that!",
            "Your positive energy is contagious!",
        ],
        "sad": [
            "You seem a bit down. I'm here for you.",
            "I'm sorry you're feeling sad. You're not alone.",
            "It's okay to feel sad sometimes. I'm here to listen.",
            "I sense some sadness. Want to talk about it?",
        ]
    }
    
    def __init__(
        self,
        responses: Optional[Dict[str, list]] = None,
        randomize: bool = True,
        name: str = "rule_generator"
    ):
        """Initialize rule-based response generator.
        
        Args:
            responses: Dictionary mapping emotions to response lists
            randomize: Whether to randomize response selection
            name: Generator name
        """
        super().__init__(name)
        self.responses = responses or self.DEFAULT_RESPONSES.copy()
        self.randomize = randomize
        
    def initialize(self) -> bool:
        """Initialize generator (nothing to do for rules)."""
        print(f"[{self.name}] Initialized with {len(self.responses)} emotion rules")
        self._is_initialized = True
        return True
    
    def generate_response(
        self,
        emotion: Emotion,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate response using rules.
        
        Args:
            emotion: Detected emotion
            context: Additional context (unused in basic rules)
            
        Returns:
            Response text
        """
        if not self._is_initialized:
            raise RuntimeError(f"{self.name} not initialized. Call initialize() first.")
        
        label = emotion.label
        
        # Get responses for this emotion
        response_list = self.responses.get(label, [])
        
        if not response_list:
            # Default fallback
            return f"I sense you're feeling {label}."
        
        # Select response
        if self.randomize:
            return random.choice(response_list)
        else:
            return response_list[0]
    
    def add_responses(self, emotion: str, responses: list):
        """Add new response templates for an emotion.
        
        Args:
            emotion: Emotion label
            responses: List of response templates
        """
        if emotion not in self.responses:
            self.responses[emotion] = []
        self.responses[emotion].extend(responses)
    
    def set_responses(self, emotion: str, responses: list):
        """Replace response templates for an emotion.
        
        Args:
            emotion: Emotion label
            responses: List of response templates
        """
        self.responses[emotion] = responses
    
    def cleanup(self):
        """Clean up resources."""
        self._is_initialized = False
