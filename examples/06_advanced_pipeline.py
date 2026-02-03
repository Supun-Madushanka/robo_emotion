"""Example 6: Advanced Pipeline - Full Customization

This example demonstrates full control over the framework:
- Custom detector configuration
- Multiple response generators with fallback
- Custom output handlers including callbacks
- Event handling
- Error recovery
"""

import sys
from pathlib import Path

# Add parent directory to path so imports work without installation
sys.path.insert(0, str(Path(__file__).parent.parent))

from robo_emotion import EmotionFramework, Emotion
from robo_emotion.detectors import FaceDetector, VoiceDetector, MultimodalFusion
from robo_emotion.generators import LLMGenerator, RuleBasedGenerator
from robo_emotion.outputs import TTSOutput, ConsoleOutput, CallbackOutput
from robo_emotion.integrations.asr import WhisperASR

print("="*60)
print("  Advanced Robo-Emotion Framework Demo")
print("="*60)
print()

# Create framework with custom settings
framework = EmotionFramework(
    sample_rate=16000,
    camera_id=0,
    show_video=True,
    verbose=True
)

# Configure detectors with custom parameters
face_detector = FaceDetector(
    model_path="models/face_emotion_detection_model.h5",
    emotions=("happy", "sad"),
    name="face_detector"
)

voice_detector = VoiceDetector(
    model_path="models/voice_model_best.h5",
    emotions=("happy", "sad"),
    sample_rate=16000,
    n_mfcc=40,
    max_len=300,
    name="voice_detector"
)

# Create multimodal fusion with custom strategy
fusion = MultimodalFusion(
    detectors=[face_detector, voice_detector],
    weights=[0.65, 0.35],  # Slightly favor face
    strategy="weighted_average",  # Try "voting" or "max_confidence"
    name="multimodal_fusion"
)

framework.set_detector(fusion)

# Setup response generator with LLM
llm_generator = LLMGenerator(
    provider="ollama",
    model="gemma3:1b",
    url="http://localhost:11434/api/generate",
    timeout=120,
    name="llm_generator"
)

framework.set_generator(llm_generator)

# Setup ASR for transcription
asr = WhisperASR(model_size="base")
framework.set_asr(asr)

# Setup multiple outputs

# 1. TTS output
tts = TTSOutput(
    engine="pyttsx3",
    rate=175,
    volume=0.95,
    name="tts_output"
)
framework.add_output(tts)

# 2. Console output with full details
console = ConsoleOutput(
    verbose=True,
    show_emotion=True,
    show_timestamp=True,
    name="console_output"
)
framework.add_output(console)

# 3. Custom callback output for special handling
def custom_output_handler(response: str, emotion: Emotion):
    """Custom output handler - could control robot hardware, update UI, etc."""
    print(f"\n{'='*50}")
    print(f"🤖 ROBOT ACTION HANDLER")
    print(f"{'='*50}")
    print(f"Emotion: {emotion.label} ({emotion.confidence:.2%})")
    print(f"Response: {response}")
    
    # Example: Control robot based on emotion
    if emotion.label == "happy":
        print("🎉 Action: Robot does happy dance!")
        # In real robot: servo.move_to("happy_pose")
    elif emotion.label == "sad":
        print("🤗 Action: Robot shows comforting gesture")
        # In real robot: servo.move_to("comforting_pose")
    
    print(f"{'='*50}\n")

callback_output = CallbackOutput(
    callback=custom_output_handler,
    name="robot_controller"
)
framework.add_output(callback_output)

# Add event handlers
@framework.on_emotion_detected
def log_emotion(emotion: Emotion):
    """Log emotion to file/database."""
    # In production: save to database, log file, etc.
    print(f"📊 [Analytics] Emotion logged: {emotion}")

@framework.on_response_generated
def analyze_response(response: str, emotion: Emotion):
    """Analyze response quality."""
    # In production: sentiment analysis, quality checks, etc.
    word_count = len(response.split())
    print(f"📝 [Analytics] Response length: {word_count} words")

# Set custom VAD and audio parameters
framework.vad_threshold = 0.01
framework.silence_limit = 0.7
framework.min_utterance = 1.0

print("\n✅ Framework configured with:")
print(f"   • Detector: {fusion.name}")
print(f"   • Generator: {llm_generator.name}")
print(f"   • Outputs: {len(framework.outputs)} handlers")
print(f"   • ASR: Whisper (base)")
print()
print("🚀 Starting advanced emotion detection pipeline...")
print("   Speak naturally and show facial expressions")
print("   Press 'q' in video window to quit")
print()

# Run the framework
try:
    framework.run()
except KeyboardInterrupt:
    print("\n⚠️  Interrupted by user")
except Exception as e:
    print(f"\n❌ Error: {e}")
finally:
    framework.stop()
    print("👋 Goodbye!")
