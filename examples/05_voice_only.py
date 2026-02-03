"""Example 5: Voice-Only Detection

This example shows how to use only voice emotion detection
(no camera/video processing).
"""

import sys
from pathlib import Path

# Add parent directory to path so imports work without installation
sys.path.insert(0, str(Path(__file__).parent.parent))

from robo_emotion import EmotionFramework
from robo_emotion.detectors import VoiceDetector
from robo_emotion.generators import TemplateGenerator
from robo_emotion.outputs import TTSOutput, ConsoleOutput
from robo_emotion.integrations.asr import WhisperASR

# Create framework
framework = EmotionFramework(
    show_video=False,  # No video window
    verbose=True
)

# Setup voice-only detector
model_path = Path(__file__).parent.parent / "models" / "voice_model_best.h5"
voice_detector = VoiceDetector(
    model_path=str(model_path),
    emotions=("happy", "sad"),
    sample_rate=16000,
    name="voice_detector"
)
framework.set_detector(voice_detector)

# Use template-based responses
generator = TemplateGenerator(
    templates={
        "happy": [
            "You sound {label} today! That's wonderful!",
            "I hear joy in your voice with {confidence:.0%} confidence!",
            "Your {label} mood is contagious!",
        ],
        "sad": [
            "I sense some {label}ness in your voice. I'm here for you.",
            "You sound {label}. Want to talk about it?",
            "It's okay to feel {label}. I'm listening.",
        ]
    }
)
framework.set_generator(generator)

# Add speech recognition
asr = WhisperASR(model_name="base")
framework.set_asr(asr)

# Add outputs
tts = TTSOutput(rate=170, volume=1.0)
console = ConsoleOutput(verbose=True)
framework.add_output(tts)
framework.add_output(console)

print("\n🎤 Voice-Only Emotion Detection")
print("This example only uses voice/audio (no video)")
print("Speak naturally to express emotions!")
print("Press Ctrl+C to quit\n")

try:
    framework.run()
except KeyboardInterrupt:
    print("\nStopping...")
    framework.stop()
