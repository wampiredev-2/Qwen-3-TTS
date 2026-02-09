"""
Qwen 3 TTS Demo Script
Generates speech from text using the Qwen3-TTS CustomVoice model.
"""

import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

def main():
    print("🎤 Qwen 3 TTS Demo")
    print("=" * 50)
    
    # Check available device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model
    print("\n📥 Loading Qwen3-TTS-12Hz-0.6B-CustomVoice model...")
    print("(This may take a few minutes on first run...)")
    
    try:
        model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            device_map=device,
            dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        )
        print("✅ Model loaded successfully!")
        
        # Get supported speakers and languages
        speakers = model.get_supported_speakers()
        languages = model.get_supported_languages()
        print(f"\n📋 Supported languages: {', '.join(languages)}")
        print(f"📋 Available speakers: {', '.join(speakers[:5])}... (and {len(speakers)-5} more)")
        
        # Generate speech samples
        print("\n🔊 Generating speech samples...")
        
        # English sample
        print("\n1. Generating English speech...")
        wavs, sr = model.generate_custom_voice(
            text="Hello! This is Qwen 3 TTS, a powerful text to speech system. I can speak multiple languages with various voices!",
            language="English",
            speaker="Ryan",  # Male English speaker
            instruct="Speak in a friendly and enthusiastic tone."
        )
        sf.write("output_english.wav", wavs[0], sr)
        print("   ✅ Saved to: output_english.wav")
        
        # Hindi sample (if you want)
        print("\n2. Generating Hindi speech...")
        wavs, sr = model.generate_custom_voice(
            text="नमस्ते! मैं क्वेन थ्री टी टी एस हूँ। मैं कई भाषाएँ बोल सकता हूँ।",
            language="Chinese",  # Use Chinese for Hindi-like text processing
            speaker="Vivian",
            instruct="Speak clearly and warmly."
        )
        sf.write("output_hindi.wav", wavs[0], sr)
        print("   ✅ Saved to: output_hindi.wav")
        
        print("\n" + "=" * 50)
        print("✨ Demo completed successfully!")
        print("\n📁 Generated files:")
        print("   - output_english.wav")
        print("   - output_hindi.wav")
        print("\nYou can play these files with any audio player.")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
