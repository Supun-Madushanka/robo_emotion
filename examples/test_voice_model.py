"""Test Voice Emotion Model

This standalone script tests the voice emotion detection model.
Useful for developers to verify the voice model is working correctly
before integrating into the framework.

Requirements:
- models/voice_model_best.h5
- Microphone access
"""

import sys
from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa
import tensorflow as tf

# Configuration
SR = 16000       
N_MFCC = 40      
MAX_LEN = 300    
DURATION = 3.0   

# Model path relative to script location
MODEL_PATH = Path(__file__).parent.parent / "models" / "voice_model_best.h5"


def load_model():
    """Load the voice emotion detection model."""
    print(f"Loading model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(str(MODEL_PATH))
    print("✓ Model loaded successfully\n")
    return model


def extract_mfcc_from_signal(y, sr=SR, n_mfcc=N_MFCC, max_len=MAX_LEN):
    """Extract MFCC features from audio signal."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    
    # Normalize
    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-9)
    
    # Pad or truncate to fixed length
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode="constant")
    else:
        mfcc = mfcc[:, :max_len]
    
    # Add batch and channel dimensions
    mfcc = mfcc[np.newaxis, ..., np.newaxis]
    return mfcc


def record_audio(duration=DURATION, sr=SR, filename="temp_voice_test.wav"):
    """Record audio from microphone."""
    print(f"🎤 Recording {duration} seconds... Speak now!")
    recording = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()
    print("✓ Recording finished\n")
    
    sf.write(filename, recording, sr)
    return filename


def predict_emotion(model, wav_path):
    """Predict emotion from audio file."""
    # Load audio
    y, sr = librosa.load(wav_path, sr=SR, mono=True)
    
    # Extract features
    mfcc_input = extract_mfcc_from_signal(y, sr)
    
    # Predict
    preds = model.predict(mfcc_input, verbose=0)
    prob_happy = float(preds[0, 0])
    prob_sad = float(preds[0, 1])
    
    if prob_happy > prob_sad:
        label = "HAPPY"
        confidence = prob_happy
    else:
        label = "SAD"
        confidence = prob_sad
    
    return label, prob_happy, prob_sad, confidence


def main():
    """Main testing loop."""
    print("=" * 50)
    print("🎵 Voice Emotion Model Tester")
    print("=" * 50)
    print()
    
    # Load model once
    model = load_model()
    
    while True:
        # Record and predict
        wav_path = record_audio()
        label, prob_happy, prob_sad, confidence = predict_emotion(model, wav_path)
        
        # Display results
        print("📊 Results:")
        print(f"  Prediction: {label}")
        print(f"  Happy probability: {prob_happy:.3f}")
        print(f"  Sad probability:   {prob_sad:.3f}")
        print(f"  Confidence:        {confidence:.3f}")
        print()
        
        # Ask to continue
        again = input("Test again? (y/n): ").strip().lower()
        if again != "y":
            break
        print()
    
    print("\n✓ Testing completed")


if __name__ == "__main__":
    main()
