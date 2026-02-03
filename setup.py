"""Setup configuration for robo-emotion framework."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README_FRAMEWORK.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="robo-emotion",
    version="0.1.0",
    description="Developer-friendly emotion detection and response generation framework for robots",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Your Name",
    author_email="your.email@example.com",
    url="https://github.com/yourusername/robo-emotion",
    packages=find_packages(),
    python_requires=">=3.10,<3.14",
    install_requires=[
        "tensorflow>=2.15.0",
        "opencv-python>=4.8.0",
        "librosa>=0.10.0",
        "sounddevice>=0.4.6",
        "openai-whisper>=20230314",
        "pyttsx3>=2.90",
        "requests>=2.31.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
    keywords="emotion detection, robotics, multimodal, llm, face detection, voice detection",
)
