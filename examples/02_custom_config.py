"""Example 2: Custom Configuration

This example shows how to customize the robot's behavior
without writing any complex code.
"""

import sys
from pathlib import Path

# Add parent directory to path so imports work without installation
sys.path.insert(0, str(Path(__file__).parent.parent))

from robo_emotion import EmotionRobot

robot = EmotionRobot(
    # Adjust fusion weights (favor face over voice)
    face_weight=0.7,
    voice_weight=0.3,
    
    # Try different fusion strategies
    # Options: "weighted_average", "voting", "max_confidence"
    fusion_strategy="weighted_average",
    
    # LLM settings
    llm_model="llama2",  # or "gemma3:1b", "neural-chat", etc.
    llm_url="http://localhost:11434/api/generate",
    
    # TTS settings
    tts_rate=180,  # Faster speech
    tts_volume=0.9,
    
    # Display settings
    show_video=True,
    console_output=True,
    verbose=True,  # Show detailed logs
)

robot.run()
