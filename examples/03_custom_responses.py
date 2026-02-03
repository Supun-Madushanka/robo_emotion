"""Example 3: Custom Response Logic

This example shows how to add your own custom logic
when emotions are detected or responses are generated.
"""

import sys
from pathlib import Path

# Add parent directory to path so imports work without installation
sys.path.insert(0, str(Path(__file__).parent.parent))

from robo_emotion import EmotionRobot, Emotion

# Create robot
robot = EmotionRobot(verbose=True)

# Add custom callback when emotion is detected
@robot.on_emotion_detected
def handle_emotion(emotion: Emotion):
    """This function is called every time an emotion is detected."""
    print(f"\n🎭 Custom Handler: Detected {emotion.label} with {emotion.confidence:.2%} confidence")
    print(f"   Modality: {emotion.modality}")
    print(f"   Probabilities: {emotion.probabilities}")
    
    # You could add custom logic here:
    # - Log to database
    # - Trigger robot actions (move, change LED color, etc.)
    # - Send notifications
    # - Update UI
    
    if emotion.label == "sad" and emotion.confidence > 0.8:
        print("   ⚠️  High confidence sadness detected - special handling!")

# Add custom callback when response is generated
@robot.on_response_generated
def handle_response(response: str, emotion: Emotion):
    """This function is called when a response is generated."""
    print(f"\n💬 Custom Handler: Generated response for {emotion.label}")
    print(f"   Response: {response}")
    
    # You could add custom logic here:
    # - Save conversation history
    # - Analyze response quality
    # - Trigger animations synchronized with speech
    # - Control robot behavior

# Run the robot
robot.run()
