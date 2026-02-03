"""Multimodal fusion detector."""

from typing import List, Optional, Dict
import numpy as np

from ..core import BaseDetector, Emotion


class MultimodalFusion(BaseDetector):
    """Fuses multiple emotion detectors into a single prediction.
    
    Combines predictions from multiple modalities (face, voice, etc.)
    using weighted averaging or other fusion strategies.
    """
    
    def __init__(
        self,
        detectors: List[BaseDetector],
        weights: Optional[List[float]] = None,
        strategy: str = "weighted_average",
        name: str = "multimodal_fusion"
    ):
        """Initialize multimodal fusion detector.
        
        Args:
            detectors: List of detectors to fuse
            weights: Fusion weights for each detector (must sum to 1.0)
            strategy: Fusion strategy ("weighted_average", "voting", "max_confidence")
            name: Detector name
        """
        super().__init__(name)
        self.detectors = detectors
        self.strategy = strategy
        
        # Set weights
        if weights is None:
            # Equal weights
            self.weights = [1.0 / len(detectors)] * len(detectors)
        else:
            if len(weights) != len(detectors):
                raise ValueError(f"Number of weights ({len(weights)}) must match number of detectors ({len(detectors)})")
            if abs(sum(weights) - 1.0) > 1e-6:
                raise ValueError(f"Weights must sum to 1.0, got {sum(weights)}")
            self.weights = weights
    
    def initialize(self) -> bool:
        """Initialize all child detectors."""
        all_initialized = True
        for detector in self.detectors:
            if not detector.initialize():
                print(f"[{self.name}] Failed to initialize {detector.name}")
                all_initialized = False
        
        self._is_initialized = all_initialized
        return all_initialized
    
    def detect(self, input_data: Dict[str, any]) -> Optional[Emotion]:
        """Detect emotion by fusing multiple detectors.
        
        Args:
            input_data: Dictionary mapping detector names to their inputs
                       e.g., {"face": frame, "voice": audio}
            
        Returns:
            Fused emotion
        """
        if not self._is_initialized:
            raise RuntimeError(f"{self.name} not initialized. Call initialize() first.")
        
        # Collect predictions from all detectors
        emotions = []
        active_weights = []
        
        for detector, weight in zip(self.detectors, self.weights):
            # Get input for this detector
            detector_input = input_data.get(detector.name)
            if detector_input is None:
                continue
            
            # Detect emotion
            emotion = detector.detect(detector_input)
            if emotion is not None:
                emotions.append(emotion)
                active_weights.append(weight)
        
        if len(emotions) == 0:
            return None
        
        # Normalize weights
        total_weight = sum(active_weights)
        active_weights = [w / total_weight for w in active_weights]
        
        # Fuse predictions
        if self.strategy == "weighted_average":
            return self._weighted_average_fusion(emotions, active_weights)
        elif self.strategy == "voting":
            return self._voting_fusion(emotions)
        elif self.strategy == "max_confidence":
            return self._max_confidence_fusion(emotions)
        else:
            raise ValueError(f"Unknown fusion strategy: {self.strategy}")
    
    def _weighted_average_fusion(self, emotions: List[Emotion], weights: List[float]) -> Emotion:
        """Fuse emotions using weighted average of probabilities."""
        # Get all emotion labels
        all_labels = set()
        for emotion in emotions:
            all_labels.update(emotion.probabilities.keys())
        
        # Compute weighted average probabilities
        fused_probs = {}
        for label in all_labels:
            prob_sum = 0.0
            for emotion, weight in zip(emotions, weights):
                prob = emotion.probabilities.get(label, 0.0)
                prob_sum += prob * weight
            fused_probs[label] = prob_sum
        
        # Get label with highest probability
        label = max(fused_probs.items(), key=lambda x: x[1])[0]
        confidence = fused_probs[label]
        
        # Collect metadata from all modalities
        metadata = {
            "fusion_strategy": "weighted_average",
            "weights": {emotions[i].modality: weights[i] for i in range(len(emotions))},
            "individual_emotions": [
                {
                    "modality": e.modality,
                    "label": e.label,
                    "confidence": e.confidence
                } for e in emotions
            ]
        }
        
        return Emotion(
            label=label,
            confidence=confidence,
            modality="multimodal",
            probabilities=fused_probs,
            metadata=metadata
        )
    
    def _voting_fusion(self, emotions: List[Emotion]) -> Emotion:
        """Fuse emotions using majority voting."""
        # Count votes for each label
        votes = {}
        for emotion in emotions:
            label = emotion.label
            votes[label] = votes.get(label, 0) + 1
        
        # Get label with most votes
        label = max(votes.items(), key=lambda x: x[1])[0]
        confidence = votes[label] / len(emotions)
        
        # Compute average probabilities
        all_labels = set()
        for emotion in emotions:
            all_labels.update(emotion.probabilities.keys())
        
        avg_probs = {}
        for lbl in all_labels:
            probs = [e.probabilities.get(lbl, 0.0) for e in emotions]
            avg_probs[lbl] = np.mean(probs)
        
        metadata = {
            "fusion_strategy": "voting",
            "votes": votes,
            "individual_emotions": [
                {
                    "modality": e.modality,
                    "label": e.label,
                    "confidence": e.confidence
                } for e in emotions
            ]
        }
        
        return Emotion(
            label=label,
            confidence=confidence,
            modality="multimodal",
            probabilities=avg_probs,
            metadata=metadata
        )
    
    def _max_confidence_fusion(self, emotions: List[Emotion]) -> Emotion:
        """Fuse emotions by selecting the one with highest confidence."""
        best_emotion = max(emotions, key=lambda e: e.confidence)
        
        metadata = {
            "fusion_strategy": "max_confidence",
            "selected_modality": best_emotion.modality,
            "individual_emotions": [
                {
                    "modality": e.modality,
                    "label": e.label,
                    "confidence": e.confidence
                } for e in emotions
            ]
        }
        
        return Emotion(
            label=best_emotion.label,
            confidence=best_emotion.confidence,
            modality="multimodal",
            probabilities=best_emotion.probabilities.copy(),
            metadata=metadata
        )
    
    def cleanup(self):
        """Clean up all child detectors."""
        for detector in self.detectors:
            detector.cleanup()
        self._is_initialized = False
