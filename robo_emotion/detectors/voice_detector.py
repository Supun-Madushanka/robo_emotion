"""Voice emotion detector."""

from pathlib import Path
from typing import Optional
import numpy as np
import librosa
import tensorflow as tf

from ..core import BaseDetector, Emotion


class VoiceDetector(BaseDetector):
    """Detects emotion from voice audio using MFCC features and neural network.
    
    Processes audio signals and extracts MFCC features for emotion classification.
    """
    
    def __init__(
        self,
        model_path: str,
        emotions: tuple = ("happy", "sad"),
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        max_len: int = 300,
        name: str = "voice_detector"
    ):
        """Initialize voice emotion detector.
        
        Args:
            model_path: Path to trained voice emotion model (.h5 file)
            emotions: Tuple of emotion labels in model output order
            sample_rate: Audio sample rate in Hz
            n_mfcc: Number of MFCC coefficients to extract
            max_len: Maximum length of MFCC sequence (padded/truncated)
            name: Detector name
        """
        super().__init__(name)
        self.model_path = Path(model_path)
        self.emotions = emotions
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.max_len = max_len
        self.model = None
        
    def initialize(self) -> bool:
        """Load voice emotion model."""
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Voice emotion model not found: {self.model_path}\n"
                    f"Please ensure the model file exists."
                )
            
            print(f"[{self.name}] Loading voice emotion model...")
            self.model = tf.keras.models.load_model(str(self.model_path))
            print(f"[{self.name}] Model loaded successfully")
            
            self._is_initialized = True
            return True
            
        except Exception as e:
            print(f"[{self.name}] Initialization failed: {e}")
            return False
    
    def detect(self, audio: np.ndarray) -> Optional[Emotion]:
        """Detect emotion from audio signal.
        
        Args:
            audio: Audio signal (numpy array, mono, float32)
            
        Returns:
            Emotion object
        """
        if not self._is_initialized:
            raise RuntimeError(f"{self.name} not initialized. Call initialize() first.")
        
        if len(audio) == 0:
            return None
        
        # Extract MFCC features
        mfcc_input = self._extract_mfcc(audio)
        
        # Predict emotion
        predictions = self.model.predict(mfcc_input, verbose=0)
        probs = predictions[0]
        label_idx = int(np.argmax(probs))
        label = self.emotions[label_idx]
        confidence = float(probs[label_idx])
        
        # Build probabilities dict
        prob_dict = {self.emotions[i]: float(probs[i]) for i in range(len(self.emotions))}
        
        return Emotion(
            label=label,
            confidence=confidence,
            modality="voice",
            probabilities=prob_dict,
            metadata={"raw_probs": probs.tolist(), "audio_duration": len(audio) / self.sample_rate}
        )
    
    def _extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features from audio signal.
        
        Args:
            audio: Audio signal
            
        Returns:
            Preprocessed MFCC features ready for model input
        """
        # Extract MFCC
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc
        )
        
        # Normalize
        mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-9)
        
        # Pad or truncate to fixed length
        if mfcc.shape[1] < self.max_len:
            pad_width = self.max_len - mfcc.shape[1]
            mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode="constant")
        else:
            mfcc = mfcc[:, :self.max_len]
        
        # Add batch and channel dimensions
        mfcc = mfcc[np.newaxis, ..., np.newaxis]
        
        return mfcc
    
    def cleanup(self):
        """Clean up resources."""
        self.model = None
        self._is_initialized = False
