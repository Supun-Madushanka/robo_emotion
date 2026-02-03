"""Example 4: Face-Only Detection

This example shows how to use only face emotion detection
(no voice/audio processing).
"""

import sys
from pathlib import Path

# Add parent directory to path so imports work without installation
sys.path.insert(0, str(Path(__file__).parent.parent))

from robo_emotion import EmotionFramework
from robo_emotion.detectors import FaceDetector
from robo_emotion.generators import RuleBasedGenerator
from robo_emotion.outputs import ConsoleOutput

# Create framework
framework = EmotionFramework(
    show_video=True,
    verbose=True
)

# Setup face-only detector
# Use absolute path relative to the script location
model_path = Path(__file__).parent.parent / "models" / "face_emotion_detection_model.h5"
face_detector = FaceDetector(
    model_path=str(model_path),
    emotions=("happy", "sad"),
    name="face_detector"
)
framework.set_detector(face_detector)

# Use simple rule-based responses (no LLM needed)
generator = RuleBasedGenerator(
    responses={
        "happy": [
            "Your smile brightens my day!",
            "I can see you're happy!",
            "You look great today!",
        ],
        "sad": [
            "I notice you seem down. I'm here for you.",
            "Want to talk about what's bothering you?",
            "It's okay to feel sad. I'm listening.",
        ]
    }
)
framework.set_generator(generator)

# Console output only (no TTS)
console = ConsoleOutput(verbose=True, show_emotion=True)
framework.add_output(console)

print("\n📸 Face-Only Emotion Detection")
print("This example only uses facial expressions (no audio)")
print("Look at the camera and express emotions!")
print("Press 'q' to quit\n")

framework.run()
