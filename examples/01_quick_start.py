"""Example 1: Quick Start - Simplest Possible Usage

This example shows how to get started with just 3 lines of code!
The robot will use default settings for everything.
"""

import sys
from pathlib import Path

# Add parent directory to path so imports work without installation
sys.path.insert(0, str(Path(__file__).parent.parent))

from robo_emotion import EmotionRobot

# That's it! This is all you need.
robot = EmotionRobot()
robot.run()

# The robot will:
# - Load pre-trained face and voice emotion models (happy/sad)
# - Use your webcam and microphone
# - Detect emotions using multimodal fusion (60% face, 40% voice)
# - Generate responses using LLM (Ollama)
# - Speak responses using TTS
# - Show video window (press 'q' to quit)
