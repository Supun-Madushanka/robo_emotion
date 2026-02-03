"""Face emotion detector."""

from pathlib import Path
from typing import Optional
import numpy as np
import cv2
import tensorflow as tf

from ..core import BaseDetector, Emotion


class FaceDetector(BaseDetector):
    """Detects emotion from facial images using CNN model.
    
    Supports detection of emotions from webcam frames or image files.
    Uses Haar Cascade for face detection and CNN for emotion classification.
    """
    
    def __init__(
        self,
        model_path: str,
        emotions: tuple = ("happy", "sad"),
        name: str = "face_detector"
    ):
        """Initialize face emotion detector.
        
        Args:
            model_path: Path to trained face emotion model (.h5 file)
            emotions: Tuple of emotion labels in model output order
            name: Detector name
        """
        super().__init__(name)
        self.model_path = Path(model_path)
        self.emotions = emotions
        self.model = None
        self.face_cascade = None
        
    def initialize(self) -> bool:
        """Load face detection and emotion models."""
        try:
            # Load emotion model
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Face emotion model not found: {self.model_path}\n"
                    f"Please ensure the model file exists."
                )
            
            print(f"[{self.name}] Loading face emotion model...")
            self.model = tf.keras.models.load_model(str(self.model_path))
            print(f"[{self.name}] Model loaded successfully")
            
            # Load face detector
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            
            if self.face_cascade.empty():
                raise RuntimeError("Failed to load Haar Cascade face detector")
            
            self._is_initialized = True
            return True
            
        except Exception as e:
            print(f"[{self.name}] Initialization failed: {e}")
            return False
    
    def detect(self, frame: np.ndarray) -> Optional[Emotion]:
        """Detect emotion from image frame.
        
        Args:
            frame: BGR image from webcam (numpy array)
            
        Returns:
            Emotion object if face detected, None otherwise
        """
        if not self._is_initialized:
            raise RuntimeError(f"{self.name} not initialized. Call initialize() first.")
        
        # Extract face ROI
        face_input, bbox = self._get_face_roi(frame)
        if face_input is None:
            return None
        
        # Predict emotion
        predictions = self.model.predict(face_input, verbose=0)
        probs = predictions[0]
        label_idx = int(np.argmax(probs))
        label = self.emotions[label_idx]
        confidence = float(probs[label_idx])
        
        # Build probabilities dict
        prob_dict = {self.emotions[i]: float(probs[i]) for i in range(len(self.emotions))}
        
        return Emotion(
            label=label,
            confidence=confidence,
            modality="face",
            probabilities=prob_dict,
            metadata={"bbox": bbox, "raw_probs": probs.tolist()}
        )
    
    def _get_face_roi(self, frame: np.ndarray) -> tuple:
        """Extract and preprocess face region from frame.
        
        Args:
            frame: BGR image
            
        Returns:
            Tuple of (preprocessed_face, bbox) or (None, None) if no face
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(60, 60)
        )
        
        if len(faces) == 0:
            return None, None
        
        # Use largest face
        x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
        
        # Extract and preprocess face
        face_gray = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face_gray, (48, 48))
        
        # Normalize
        face_norm = face_resized.astype("float32") / 255.0
        face_norm = np.expand_dims(face_norm, axis=-1)  # Add channel dim
        face_norm = np.expand_dims(face_norm, axis=0)   # Add batch dim
        
        bbox = (x, y, w, h)
        return face_norm, bbox
    
    def cleanup(self):
        """Clean up resources."""
        self.model = None
        self.face_cascade = None
        self._is_initialized = False
