"""Test Face Emotion Model

This standalone script tests the face emotion detection model.
Useful for developers to verify the face model is working correctly
before integrating into the framework.

Requirements:
- models/face_emotion_detection_model.h5
- Webcam access

Press 'q' to quit
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

# Model path relative to script location
MODEL_PATH = Path(__file__).parent.parent / "models" / "face_emotion_detection_model.h5"

# Emotion labels
CLASS_LABELS = ["HAPPY", "SAD"]


def load_model():
    """Load the face emotion detection model."""
    print(f"Loading model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(str(MODEL_PATH))
    print("✓ Model loaded successfully\n")
    return model


def main():
    """Main testing loop."""
    print("=" * 50)
    print("😊 Face Emotion Model Tester")
    print("=" * 50)
    print()
    
    # Load model
    model = load_model()
    
    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    
    # Open webcam
    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Cannot access webcam")
        return
    
    print("✓ Webcam opened")
    print("\nInstructions:")
    print("  - Look at the camera")
    print("  - Try different expressions (happy/sad)")
    print("  - Press 'q' to quit\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Error: Cannot read from webcam")
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Crop and preprocess face
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face.astype("float32") / 255.0
            face = np.expand_dims(face, axis=-1)  # Add channel dimension
            face = np.expand_dims(face, axis=0)   # Add batch dimension
            
            # Predict emotion
            preds = model.predict(face, verbose=0)
            
            # Get predicted class and probabilities
            class_id = np.argmax(preds)
            emotion = CLASS_LABELS[class_id]
            confidence = preds[0][class_id]
            
            # Display emotion label above face
            label_text = f"{emotion} ({confidence:.2f})"
            cv2.putText(
                frame, label_text, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
            )
            
            # Display probabilities on frame
            prob_text = f"H:{preds[0][0]:.2f} S:{preds[0][1]:.2f}"
            cv2.putText(
                frame, prob_text, (x, y + h + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
            )
        
        # Display face count
        cv2.putText(
            frame, f"Faces: {len(faces)}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )
        
        # Display instructions
        cv2.putText(
            frame, "Press 'q' to quit", (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )
        
        # Show frame
        cv2.imshow("Face Emotion Model Test", frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_count += 1
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\n✓ Testing completed")


if __name__ == "__main__":
    main()
