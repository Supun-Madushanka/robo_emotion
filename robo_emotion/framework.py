"""Core emotion detection framework."""

import sys
import time
import queue
import threading
from typing import Optional, List, Dict, Any, Callable
import numpy as np
import cv2
import sounddevice as sd

# Fix audio device for Linux
if sys.platform.startswith('linux'):
    try:
        sd.default.device = 'pulse'
    except Exception:
        pass

from .core import Emotion, EmotionResult, BaseDetector, BaseResponseGenerator, BaseOutput
from .integrations.asr import WhisperASR


class EmotionFramework:
    """Core emotion detection and response framework.
    
    Coordinates emotion detection from multiple sources (camera, microphone),
    generates appropriate responses, and handles output.
    
    This is the low-level API that provides full control over all components.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        camera_id: int = 0,
        show_video: bool = True,
        verbose: bool = False
    ):
        """Initialize emotion framework.
        
        Args:
            sample_rate: Audio sample rate in Hz
            camera_id: Camera device ID
            show_video: Whether to show video window
            verbose: Whether to print verbose logs
        """
        self.sample_rate = sample_rate
        self.camera_id = camera_id
        self.show_video = show_video
        self.verbose = verbose
        
        # Components
        self.detector: Optional[BaseDetector] = None
        self.generator: Optional[BaseResponseGenerator] = None
        self.outputs: List[BaseOutput] = []
        self.asr: Optional[WhisperASR] = None
        
        # Threading and state
        self.stop_event = threading.Event()
        self.robot_busy_event = threading.Event()
        self.utterance_queue: "queue.Queue[tuple[np.ndarray, Any]]" = queue.Queue()
        
        self.state_lock = threading.Lock()
        self.is_talking = False
        self.current_frame = None
        self.last_face_bbox = None
        self.last_face_label = None
        
        # Event callbacks
        self._on_emotion_callbacks: List[Callable[[Emotion], None]] = []
        self._on_response_callbacks: List[Callable[[str, Emotion], None]] = []
        
        # Audio settings
        self.vad_threshold = 0.01
        self.silence_limit = 0.7
        self.min_utterance = 1.0
        self.block_duration = 0.1
        
    def set_detector(self, detector: BaseDetector):
        """Set emotion detector.
        
        Args:
            detector: Detector instance (can be multimodal fusion)
        """
        self.detector = detector
        
    def set_generator(self, generator: BaseResponseGenerator):
        """Set response generator.
        
        Args:
            generator: Response generator instance
        """
        self.generator = generator
        
    def add_output(self, output: BaseOutput):
        """Add output handler.
        
        Args:
            output: Output handler instance
        """
        self.outputs.append(output)
        
    def set_asr(self, asr: WhisperASR):
        """Set ASR (speech recognition) engine.
        
        Args:
            asr: ASR instance
        """
        self.asr = asr
        
    def on_emotion_detected(self, callback: Callable[[Emotion], None]):
        """Register callback for emotion detection events.
        
        Args:
            callback: Function to call when emotion is detected
        """
        self._on_emotion_callbacks.append(callback)
        
    def on_response_generated(self, callback: Callable[[str, Emotion], None]):
        """Register callback for response generation events.
        
        Args:
            callback: Function to call when response is generated
        """
        self._on_response_callbacks.append(callback)
        
    def initialize(self) -> bool:
        """Initialize all components.
        
        Returns:
            True if all components initialized successfully
        """
        if self.verbose:
            print("[Framework] Initializing components...")
        
        # Initialize detector
        if self.detector:
            if not self.detector.initialize():
                print("[Framework] ERROR: Failed to initialize detector")
                return False
        else:
            print("[Framework] ERROR: No detector set")
            return False
        
        # Initialize generator
        if self.generator:
            if not self.generator.initialize():
                print("[Framework] ERROR: Failed to initialize generator")
                return False
        else:
            print("[Framework] WARNING: No generator set, responses will be empty")
        
        # Initialize outputs
        for output in self.outputs:
            if not output.initialize():
                print(f"[Framework] WARNING: Failed to initialize output {output.name}")
        
        if self.verbose:
            print("[Framework] All components initialized")
        
        return True
        
    def run(self):
        """Run the emotion detection framework.
        
        This starts all threads and runs until stopped (press 'q' in video window).
        """
        if not self.initialize():
            print("[Framework] Initialization failed, cannot run")
            return
        
        print("\n" + "="*60)
        print("  Robo-Emotion Framework Running")
        print("="*60)
        print("  • Speak naturally to interact")
        print("  • Press 'q' in video window to quit")
        print("="*60 + "\n")
        
        # Start threads
        camera_thread = threading.Thread(target=self._camera_loop, daemon=True, name="Camera")
        audio_thread = threading.Thread(target=self._audio_loop, daemon=True, name="Audio")
        processing_thread = threading.Thread(target=self._processing_loop, daemon=True, name="Processing")
        
        camera_thread.start()
        audio_thread.start()
        processing_thread.start()
        
        # Wait for stop event
        try:
            while not self.stop_event.is_set():
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n[Framework] Interrupted by user")
        
        # Cleanup
        self.stop()
        
        # Wait for threads
        camera_thread.join(timeout=2)
        audio_thread.join(timeout=2)
        processing_thread.join(timeout=2)
        
        print("[Framework] Shutdown complete")
        
    def stop(self):
        """Stop the framework."""
        print("\n[Framework] Stopping...")
        self.stop_event.set()
        
        # Cleanup components
        if self.detector:
            self.detector.cleanup()
        if self.generator:
            self.generator.cleanup()
        for output in self.outputs:
            output.cleanup()
            
    def _camera_loop(self):
        """Camera capture loop (runs in separate thread)."""
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print("[Framework] ERROR: Could not open camera")
            self.stop_event.set()
            return
        
        frame_count = 0
        
        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detect face emotion continuously (every 3 frames)
            if frame_count % 3 == 0 and hasattr(self.detector, 'detectors'):
                # Find face detector
                for sub_detector in self.detector.detectors:
                    if 'face' in sub_detector.name:
                        try:
                            face_emotion = sub_detector.detect(frame)
                            if face_emotion:
                                with self.state_lock:
                                    self.last_face_bbox = face_emotion.metadata.get('bbox')
                                    self.last_face_label = face_emotion.label
                        except Exception:
                            pass
                        break
            
            with self.state_lock:
                self.current_frame = frame.copy()
            
            # Display video if enabled
            if self.show_video:
                display_frame = frame.copy()
                
                # Draw face bbox if available
                with self.state_lock:
                    if self.last_face_bbox is not None:
                        x, y, w, h = self.last_face_bbox
                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                        
                        if self.last_face_label is not None:
                            cv2.putText(
                                display_frame,
                                f"Face: {self.last_face_label}",
                                (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 255),
                                2
                            )
                
                cv2.putText(
                    display_frame,
                    "Speak normally. Press 'q' to quit.",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                
                cv2.imshow("Robo-Emotion Framework", display_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.stop_event.set()
                    break
        
        cap.release()
        if self.show_video:
            cv2.destroyAllWindows()
            
    def _audio_loop(self):
        """Audio capture loop (runs in separate thread)."""
        blocksize = int(self.block_duration * self.sample_rate)
        silence_time = 0.0
        speech_start_time = None
        speech_chunks = []
        
        try:
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                blocksize=blocksize,
                dtype='float32'
            )
            stream.start()
            if self.verbose:
                print("[Framework] Audio stream started")
                
            # Warmup
            warmup_blocks = int(0.5 / self.block_duration)
            for _ in range(warmup_blocks):
                try:
                    stream.read(blocksize)
                except Exception:
                    pass
                    
        except Exception as e:
            print(f"[Framework] ERROR: Could not open audio stream: {e}")
            self.stop_event.set()
            return
        
        try:
            while not self.stop_event.is_set():
                # Skip if robot is busy or TTS is speaking
                is_tts_speaking = any(
                    hasattr(output, 'is_speaking') and output.is_speaking() 
                    for output in self.outputs
                )
                
                if self.robot_busy_event.is_set() or is_tts_speaking:
                    silence_time = 0.0
                    speech_start_time = None
                    speech_chunks.clear()
                    with self.state_lock:
                        self.is_talking = False
                    try:
                        stream.read(blocksize)
                    except Exception:
                        pass
                    time.sleep(0.02)
                    continue
                
                # Read audio
                try:
                    indata, _ = stream.read(blocksize)
                except Exception:
                    time.sleep(0.01)
                    continue
                
                audio = indata[:, 0].copy()
                rms = np.sqrt(np.mean(audio ** 2))
                
                # Voice activity detection
                if rms > self.vad_threshold:
                    speech_chunks.append(audio)
                    
                    with self.state_lock:
                        if not self.is_talking:
                            self.is_talking = True
                    
                    if speech_start_time is None:
                        speech_start_time = time.time()
                        print("\n[INFO] Speech detected...")
                    silence_time = 0.0
                else:
                    if speech_start_time is not None:
                        silence_time += self.block_duration
                        
                        if silence_time >= self.silence_limit:
                            duration = time.time() - speech_start_time
                            
                            with self.state_lock:
                                self.is_talking = False
                                current_frame = self.current_frame.copy() if self.current_frame is not None else None
                            
                            if duration >= self.min_utterance and len(speech_chunks) > 0:
                                full_signal = np.concatenate(speech_chunks)
                                self.utterance_queue.put((full_signal, current_frame))
                                if self.verbose:
                                    print(f"[INFO] Utterance finished (~{duration:.2f}s).")
                            speech_chunks = []
                            speech_start_time = None
                            silence_time = 0.0
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
                
    def _processing_loop(self):
        """Process utterances and generate responses (runs in separate thread)."""
        while not self.stop_event.is_set():
            try:
                audio, frame = self.utterance_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            
            self.robot_busy_event.set()
            
            try:
                result = self._process_utterance(audio, frame)
                
                if result.success and result.response:
                    # Fire callbacks
                    if result.emotion:
                        for callback in self._on_emotion_callbacks:
                            try:
                                callback(result.emotion)
                            except Exception as e:
                                print(f"[Framework] Callback error: {e}")
                    
                    for callback in self._on_response_callbacks:
                        try:
                            callback(result.response, result.emotion)
                        except Exception as e:
                            print(f"[Framework] Callback error: {e}")
                    
                    # Output response
                    for output in self.outputs:
                        try:
                            output.output(result.response, result.emotion)
                        except Exception as e:
                            print(f"[Framework] Output error ({output.name}): {e}")
                            
            except Exception as e:
                print(f"[Framework] Processing error: {e}")
            finally:
                self.robot_busy_event.clear()
                
    def _process_utterance(self, audio: np.ndarray, frame: Optional[np.ndarray]) -> EmotionResult:
        """Process an utterance and generate response.
        
        Args:
            audio: Audio signal
            frame: Video frame (optional)
            
        Returns:
            EmotionResult with emotion and response
        """
        result = EmotionResult()
        
        try:
            # Transcribe audio if ASR available
            transcription = ""
            if self.asr:
                try:
                    transcription = self.asr.transcribe(audio, self.sample_rate)
                except Exception as e:
                    if self.verbose:
                        print(f"[Framework] ASR failed: {e}")
            
            # Detect emotion
            voice_emotion = None
            face_emotion = None
            
            if self.detector:
                # Prepare input data for detector
                input_data = {}
                
                # Check if detector needs specific modalities
                if hasattr(self.detector, 'detectors'):
                    # Multimodal detector - get individual emotions first
                    for sub_detector in self.detector.detectors:
                        if 'face' in sub_detector.name and frame is not None:
                            input_data[sub_detector.name] = frame
                            try:
                                face_emotion = sub_detector.detect(frame)
                            except Exception:
                                pass
                        elif 'voice' in sub_detector.name:
                            input_data[sub_detector.name] = audio
                            try:
                                voice_emotion = sub_detector.detect(audio)
                            except Exception:
                                pass
                else:
                    # Single detector - pass appropriate input
                    if 'face' in self.detector.name and frame is not None:
                        emotion = self.detector.detect(frame)
                    elif 'voice' in self.detector.name:
                        emotion = self.detector.detect(audio)
                    else:
                        emotion = self.detector.detect({"audio": audio, "frame": frame})
                
                # If multimodal, use input_data dict
                if input_data:
                    emotion = self.detector.detect(input_data)
                
                if emotion:
                    result.emotion = emotion
                    
                    # Print detailed output like old system
                    labels = self.detector.detectors[0].emotions if hasattr(self.detector, 'detectors') else ('happy', 'sad')
                    
                    # Voice probabilities
                    if voice_emotion:
                        voice_probs = [voice_emotion.probabilities.get(l, 0.0) for l in labels]
                        print(f"[VOICE] probs {list(labels)}: {voice_probs} => {voice_emotion.label}")
                    
                    # Face probabilities
                    if face_emotion:
                        face_probs = [face_emotion.probabilities.get(l, 0.0) for l in labels]
                        print(f"[FACE]  avg  {list(labels)}: {face_probs} => {face_emotion.label}")
                    
                    # Fused probabilities
                    fused_probs = [emotion.probabilities.get(l, 0.0) for l in labels]
                    print(f"[FUSED] probs {list(labels)}: {fused_probs} => {emotion.label}")
                    
                    # User text
                    if transcription:
                        print(f"[USER TEXT] {transcription}")
                    
                    # Update UI state
                    if 'face' in emotion.modality and emotion.metadata.get('bbox'):
                        with self.state_lock:
                            self.last_face_bbox = emotion.metadata['bbox']
                            self.last_face_label = emotion.label
            
            # Generate response
            if self.generator and result.emotion:
                context = {"transcription": transcription} if transcription else None
                response = self.generator.generate_response(result.emotion, context)
                result.response = response
            
            return result
            
        except Exception as e:
            result.success = False
            result.error = str(e)
            if self.verbose:
                print(f"[Framework] Error processing utterance: {e}")
            return result
