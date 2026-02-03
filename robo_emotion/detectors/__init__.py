"""Detector components."""

from .face_detector import FaceDetector
from .voice_detector import VoiceDetector
from .multimodal import MultimodalFusion

__all__ = ["FaceDetector", "VoiceDetector", "MultimodalFusion"]
