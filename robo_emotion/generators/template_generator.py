"""Template-based response generator."""

from typing import Dict, Any, Optional
from ..core import BaseResponseGenerator, Emotion


class TemplateGenerator(BaseResponseGenerator):
    """Generate responses using string templates.
    
    Allows for variable substitution in response templates.
    More flexible than pure rule-based, simpler than LLM.
    """
    
    # Default templates
    DEFAULT_TEMPLATES = {
        "happy": [
            "I can see you're {label}! That's great!",
            "Your {label} mood is wonderful to see!",
            "You're feeling {label} with {confidence:.0%} confidence - amazing!",
        ],
        "sad": [
            "I notice you're feeling {label}. I'm here for you.",
            "It seems you're {label}. Want to talk about it?",
            "I sense some {label}ness. How can I help?",
        ]
    }
    
    def __init__(
        self,
        templates: Optional[Dict[str, list]] = None,
        name: str = "template_generator"
    ):
        """Initialize template-based response generator.
        
        Args:
            templates: Dictionary mapping emotions to template lists
            name: Generator name
        """
        super().__init__(name)
        self.templates = templates or self.DEFAULT_TEMPLATES.copy()
        self._template_index = {}  # Track which template to use next
        
    def initialize(self) -> bool:
        """Initialize generator."""
        print(f"[{self.name}] Initialized with {len(self.templates)} emotion templates")
        self._is_initialized = True
        return True
    
    def generate_response(
        self,
        emotion: Emotion,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate response using templates.
        
        Args:
            emotion: Detected emotion
            context: Additional context for template variables
            
        Returns:
            Response text
        """
        if not self._is_initialized:
            raise RuntimeError(f"{self.name} not initialized. Call initialize() first.")
        
        label = emotion.label
        
        # Get templates for this emotion
        template_list = self.templates.get(label, [])
        
        if not template_list:
            # Default fallback
            return f"I sense you're feeling {label}."
        
        # Round-robin template selection for variety
        if label not in self._template_index:
            self._template_index[label] = 0
        
        idx = self._template_index[label]
        template = template_list[idx]
        
        # Update index for next time
        self._template_index[label] = (idx + 1) % len(template_list)
        
        # Prepare variables for template
        variables = {
            "label": emotion.label,
            "confidence": emotion.confidence,
            "modality": emotion.modality,
        }
        
        # Add context variables if provided
        if context:
            variables.update(context)
        
        # Format template
        try:
            response = template.format(**variables)
        except KeyError as e:
            print(f"[{self.name}] Warning: Missing template variable {e}")
            response = f"I sense you're feeling {label}."
        
        return response
    
    def add_templates(self, emotion: str, templates: list):
        """Add new templates for an emotion.
        
        Args:
            emotion: Emotion label
            templates: List of template strings
        """
        if emotion not in self.templates:
            self.templates[emotion] = []
        self.templates[emotion].extend(templates)
    
    def set_templates(self, emotion: str, templates: list):
        """Replace templates for an emotion.
        
        Args:
            emotion: Emotion label
            templates: List of template strings
        """
        self.templates[emotion] = templates
        self._template_index[emotion] = 0
    
    def cleanup(self):
        """Clean up resources."""
        self._template_index.clear()
        self._is_initialized = False
