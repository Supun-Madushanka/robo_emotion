"""Simple high-level API for emotion robot."""

from pathlib import Path
from typing import Optional

from .framework import EmotionFramework
from .detectors import FaceDetector, VoiceDetector, MultimodalFusion
from .generators import LLMGenerator, RuleBasedGenerator
from .outputs import TTSOutput, ConsoleOutput
from .integrations.asr import WhisperASR


class EmotionRobot:
    """Simple, developer-friendly emotion detection robot.
    
    This is the high-level API - just instantiate and call run()!
    
    Example:
        >>> robot = EmotionRobot()
        >>> robot.run()
    """
    
    def __init__(
        self,
        # Model paths
        face_model: Optional[str] = None,
        voice_model: Optional[str] = None,
        emotions: tuple = ("happy", "sad"),
        
        # Fusion settings
        face_weight: float = 0.6,
        voice_weight: float = 0.4,
        fusion_strategy: str = "weighted_average",
        
        # LLM settings
        llm_provider: str = "ollama",
        llm_model: str = "gemma3:1b",
        llm_url: str = "http://localhost:11434/api/generate",
        llm_timeout: int = 120,
        use_llm: bool = True,
        
        # ASR settings
        asr_model: str = "base",
        use_asr: bool = True,
        
        # TTS settings
        tts_engine: str = "pyttsx3",
        tts_rate: int = 170,
        tts_volume: float = 1.0,
        use_tts: bool = True,
        
        # Hardware settings
        camera_id: int = 0,
        sample_rate: int = 16000,
        
        # Behavior settings
        show_video: bool = True,
        console_output: bool = True,
        verbose: bool = False
    ):
        """Initialize emotion robot with configuration.
        
        Args:
            face_model: Path to face emotion model (.h5 file)
            voice_model: Path to voice emotion model (.h5 file)
            emotions: Tuple of emotion labels
            face_weight: Weight for face detection in fusion (0-1)
            voice_weight: Weight for voice detection in fusion (0-1)
            fusion_strategy: Fusion strategy ("weighted_average", "voting", "max_confidence")
            llm_provider: LLM provider ("ollama")
            llm_model: LLM model name
            llm_url: LLM API URL
            llm_timeout: LLM request timeout (seconds)
            use_llm: Whether to use LLM for responses (fallback to rule-based if False)
            asr_model: Whisper ASR model size
            use_asr: Whether to use speech recognition
            tts_engine: TTS engine ("pyttsx3")
            tts_rate: TTS speech rate (words per minute)
            tts_volume: TTS volume (0.0 to 1.0)
            use_tts: Whether to use text-to-speech
            camera_id: Camera device ID
            sample_rate: Audio sample rate in Hz
            show_video: Whether to show video window
            console_output: Whether to print to console
            verbose: Whether to print verbose logs
        """
        # Find default model paths if not specified
        if face_model is None or voice_model is None:
            default_models_dir = Path(__file__).parent.parent / "models"
            if face_model is None:
                face_model = str(default_models_dir / "face_emotion_detection_model.h5")
            if voice_model is None:
                voice_model = str(default_models_dir / "voice_model_best.h5")
        
        # Store config
        self.config = {
            "face_model": face_model,
            "voice_model": voice_model,
            "emotions": emotions,
            "face_weight": face_weight,
            "voice_weight": voice_weight,
            "fusion_strategy": fusion_strategy,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_url": llm_url,
            "llm_timeout": llm_timeout,
            "use_llm": use_llm,
            "asr_model": asr_model,
            "use_asr": use_asr,
            "tts_engine": tts_engine,
            "tts_rate": tts_rate,
            "tts_volume": tts_volume,
            "use_tts": use_tts,
            "camera_id": camera_id,
            "sample_rate": sample_rate,
            "show_video": show_video,
            "console_output": console_output,
            "verbose": verbose,
        }
        
        # Create framework
        self.framework = EmotionFramework(
            sample_rate=sample_rate,
            camera_id=camera_id,
            show_video=show_video,
            verbose=verbose
        )
        
        # Setup components
        self._setup_detector()
        self._setup_generator()
        self._setup_outputs()
        
        if use_asr:
            self._setup_asr()
    
    def _setup_detector(self):
        """Setup emotion detector (multimodal fusion)."""
        # Create face detector
        face_detector = FaceDetector(
            model_path=self.config["face_model"],
            emotions=self.config["emotions"],
            name="face_detector"
        )
        
        # Create voice detector
        voice_detector = VoiceDetector(
            model_path=self.config["voice_model"],
            emotions=self.config["emotions"],
            sample_rate=self.config["sample_rate"],
            name="voice_detector"
        )
        
        # Create fusion
        fusion = MultimodalFusion(
            detectors=[face_detector, voice_detector],
            weights=[self.config["face_weight"], self.config["voice_weight"]],
            strategy=self.config["fusion_strategy"]
        )
        
        self.framework.set_detector(fusion)
    
    def _setup_generator(self):
        """Setup response generator."""
        if self.config["use_llm"]:
            # Use LLM generator
            generator = LLMGenerator(
                provider=self.config["llm_provider"],
                model=self.config["llm_model"],
                url=self.config["llm_url"],
                timeout=self.config["llm_timeout"]
            )
        else:
            # Use rule-based generator
            generator = RuleBasedGenerator(
                responses={
                    "happy": "I'm glad you're feeling happy! How can I help you today?",
                    "sad": "I'm sorry you're feeling sad. Would you like to talk about it?"
                }
            )
        
        self.framework.set_generator(generator)
    
    def _setup_outputs(self):
        """Setup output handlers."""
        if self.config["console_output"]:
            self.framework.add_output(ConsoleOutput(show_timestamp=False))
        
        if self.config["use_tts"]:
            tts_output = TTSOutput(
                rate=self.config["tts_rate"],
                volume=self.config["tts_volume"]
            )
            self.framework.add_output(tts_output)
    
    def _setup_asr(self):
        """Setup ASR (speech recognition)."""
        asr = WhisperASR(model_name=self.config["asr_model"])
        self.framework.set_asr(asr)
    
    def run(self):
        """Run the emotion robot.
        
        This starts all components and runs until stopped.
        """
        self.framework.run()
