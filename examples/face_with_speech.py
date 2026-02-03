"""Example 6: Face Emotion with Speech Recognition

This example uses:
- Face emotion detection (happy/sad from facial expressions)
- Speech recognition (Whisper ASR to understand what you said)
- LLM-based responses (considers BOTH emotion + what you said)
- TTS output (robot speaks back)

Difference from 01_quick_start.py:
- 01_quick_start.py: Uses BOTH face + voice emotions (multimodal)
- This example: Uses ONLY face emotion + speech text

Perfect for robots that:
- Don't need voice emotion analysis
- Only care about visual emotion detection
- Still need to understand what the user said
"""

import sys
from pathlib import Path

# Add parent directory to path so imports work without installation
sys.path.insert(0, str(Path(__file__).parent.parent))

from robo_emotion import EmotionFramework
from robo_emotion.detectors import FaceDetector
from robo_emotion.generators import LLMGenerator
from robo_emotion.outputs import TTSOutput, ConsoleOutput
from robo_emotion.integrations.asr import WhisperASR

print("\n🤖 Face Emotion + Speech Recognition Robot")
print("=" * 50)
print("This robot:")
print("  - Detects your facial emotions (happy/sad)")
print("  - Listens to what you say")
print("  - Responds based on your face + words")
print("\nSpeak naturally and look at the camera!")
print("Press 'q' to quit\n")

# Create framework
framework = EmotionFramework(
    show_video=True,
    verbose=True
)

# Setup face-only detector
model_path = Path(__file__).parent.parent / "models" / "face_emotion_detection_model.h5"
face_detector = FaceDetector(
    model_path=str(model_path),
    emotions=("happy", "sad"),
    name="face_detector"
)
framework.set_detector(face_detector)

# Setup LLM generator (responds to emotion + text)
generator = LLMGenerator(
    provider="ollama",
    model="gemma3:1b",
    url="http://localhost:11434/api/generate",
    timeout=120
)
framework.set_generator(generator)

# Setup speech recognition (Whisper)
asr = WhisperASR(model_name="base")
framework.set_asr(asr)

# Setup outputs
tts = TTSOutput(rate=170, volume=1.0)
console = ConsoleOutput(verbose=True, show_emotion=True)
framework.add_output(tts)
framework.add_output(console)

# Run the robot
framework.run()
