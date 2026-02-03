#!/usr/bin/env python
"""Test framework imports and basic structure."""

print("Testing robo-emotion framework imports...")
print("=" * 60)

try:
    # Test core imports
    print("\n1. Testing core imports...")
    from robo_emotion.core import Emotion, EmotionResult, BaseDetector, BaseResponseGenerator, BaseOutput
    print("   ✅ Core modules imported successfully")
    
    # Test detector imports
    print("\n2. Testing detector imports...")
    from robo_emotion.detectors import FaceDetector, VoiceDetector, MultimodalFusion
    print("   ✅ Detector modules imported successfully")
    
    # Test generator imports
    print("\n3. Testing generator imports...")
    from robo_emotion.generators import LLMGenerator, RuleBasedGenerator, TemplateGenerator
    print("   ✅ Generator modules imported successfully")
    
    # Test output imports
    print("\n4. Testing output imports...")
    from robo_emotion.outputs import TTSOutput, ConsoleOutput, CallbackOutput
    print("   ✅ Output modules imported successfully")
    
    # Test framework imports
    print("\n5. Testing framework imports...")
    from robo_emotion import EmotionFramework, EmotionRobot
    print("   ✅ Framework modules imported successfully")
    
    # Test creating an Emotion object
    print("\n6. Testing Emotion data structure...")
    emotion = Emotion(
        label="happy",
        confidence=0.85,
        modality="face",
        probabilities={"happy": 0.85, "sad": 0.15}
    )
    print(f"   ✅ Created emotion: {emotion}")
    
    # Test creating detectors (without initializing)
    print("\n7. Testing detector instantiation...")
    face_detector = FaceDetector(
        model_path="models/face_emotion_detection_model.h5",
        emotions=("happy", "sad")
    )
    voice_detector = VoiceDetector(
        model_path="models/voice_model_best.h5",
        emotions=("happy", "sad")
    )
    print(f"   ✅ Created detectors: {face_detector}, {voice_detector}")
    
    # Test creating fusion
    print("\n8. Testing multimodal fusion...")
    fusion = MultimodalFusion(
        detectors=[face_detector, voice_detector],
        weights=[0.6, 0.4]
    )
    print(f"   ✅ Created fusion: {fusion}")
    
    # Test creating generators (without initializing)
    print("\n9. Testing generator instantiation...")
    rule_gen = RuleBasedGenerator()
    template_gen = TemplateGenerator()
    print(f"   ✅ Created generators: {rule_gen}, {template_gen}")
    
    # Test creating outputs (without initializing)
    print("\n10. Testing output instantiation...")
    console = ConsoleOutput()
    print(f"   ✅ Created output: {console}")
    
    print("\n" + "=" * 60)
    print("🎉 ALL TESTS PASSED!")
    print("=" * 60)
    print("\nThe framework is ready to use!")
    print("Try running: python examples/01_quick_start.py")
    print()
    
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
