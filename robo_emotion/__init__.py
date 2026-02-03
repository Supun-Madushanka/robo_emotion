"""Robo-Emotion Framework.

A developer-friendly emotion detection and response generation framework for robots.
Supports multimodal emotion detection (face + voice) with LLM-powered responses.

Quick Start:
    >>> from robo_emotion import EmotionRobot
    >>> robot = EmotionRobot()
    >>> robot.run()

Advanced Usage:
    >>> from robo_emotion import EmotionFramework
    >>> from robo_emotion.detectors import FaceDetector, VoiceDetector
    >>> from robo_emotion.generators import LLMGenerator
    >>> 
    >>> framework = EmotionFramework()
    >>> framework.set_detector(FaceDetector("models/face_model.h5"))
    >>> framework.set_generator(LLMGenerator())
    >>> framework.run()
"""

__version__ = "0.1.0"

# High-level API
from .robot import EmotionRobot

# Core framework
from .framework import EmotionFramework

# Core types
from .core import Emotion, EmotionResult

# Components
from .detectors import FaceDetector, VoiceDetector, MultimodalFusion
from .generators import LLMGenerator, RuleBasedGenerator, TemplateGenerator
from .outputs import TTSOutput, ConsoleOutput, CallbackOutput

__all__ = [
    # Version
    "__version__",
    
    # Simple API
    "EmotionRobot",
    
    # Core framework
    "EmotionFramework",
    
    # Data types
    "Emotion",
    "EmotionResult",
    
    # Detectors
    "FaceDetector",
    "VoiceDetector",
    "MultimodalFusion",
    
    # Generators
    "LLMGenerator",
    "RuleBasedGenerator",
    "TemplateGenerator",
    
    # Outputs
    "TTSOutput",
    "ConsoleOutput",
    "CallbackOutput",
]
