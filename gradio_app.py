"""
Qwen 3 TTS Gradio Web Interface
Interactive web UI for generating speech from text.
"""

import torch
import gradio as gr
from qwen_tts import Qwen3TTSModel
import tempfile
import os

# Global model variable
model = None
device = None

def load_model():
    """Load the TTS model once at startup"""
    global model, device
    
    if model is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"Loading model on {device}...")
        
        model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            device_map=device,
            dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        )
        print("Model loaded successfully!")
    
    return model

def generate_speech(text, language, speaker, instruct):
    """Generate speech from text input"""
    
    if not text or not text.strip():
        return None, "Please enter some text to generate speech."
    
    try:
        # Load model if not already loaded
        tts_model = load_model()
        
        # Generate speech
        wavs, sr = tts_model.generate_custom_voice(
            text=text,
            language=language if language != "Auto" else "Auto",
            speaker=speaker,
            instruct=instruct if instruct.strip() else None,
        )
        
        # Save to temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        import soundfile as sf
        sf.write(temp_file.name, wavs[0], sr)
        
        message = f"✅ Generated {len(wavs[0])/sr:.2f}s of speech at {sr}Hz"
        return temp_file.name, message
        
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

# Get supported speakers and languages
def get_speakers():
    tts_model = load_model()
    return tts_model.get_supported_speakers()

def get_languages():
    tts_model = load_model()
    langs = tts_model.get_supported_languages()
    return ["Auto"] + langs

# Create Gradio interface
def create_ui():
    """Create the Gradio UI"""
    
    with gr.Blocks(title="Qwen 3 TTS", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            """
            # 🎤 Qwen 3 TTS - Text to Speech
            Generate natural-sounding speech from text using Qwen3-TTS-12Hz-0.6B-CustomVoice model.
            """
        )
        
        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(
                    label="Text to Speak",
                    placeholder="Enter the text you want to convert to speech...",
                    lines=5,
                    value="Hello! This is Qwen 3 TTS, a powerful text to speech system."
                )
                
                with gr.Row():
                    language_dropdown = gr.Dropdown(
                        label="Language",
                        choices=get_languages(),
                        value="Auto",
                        interactive=True
                    )
                    
                    speaker_dropdown = gr.Dropdown(
                        label="Speaker Voice",
                        choices=get_speakers(),
                        value="Ryan",
                        interactive=True
                    )
                
                instruct_input = gr.Textbox(
                    label="Voice Instruction (Optional)",
                    placeholder="e.g., 'Speak in a friendly and enthusiastic tone' or 'Very happy and excited'",
                    lines=2
                )
                
                generate_btn = gr.Button("🔊 Generate Speech", variant="primary", size="lg")
            
            with gr.Column():
                audio_output = gr.Audio(
                    label="Generated Speech",
                    type="filepath"
                )
                
                status_output = gr.Textbox(
                    label="Status",
                    interactive=False
                )
        
        # Example inputs
        gr.Markdown("### 📝 Example Prompts")
        gr.Examples(
            examples=[
                ["Hello! Welcome to Qwen 3 TTS. I can speak in multiple languages with various voices.", "English", "Ryan", "Speak in a friendly and welcoming tone"],
                ["The quick brown fox jumps over the lazy dog.", "English", "Emma", "Speak clearly and slowly"],
                ["नमस्ते! मैं कई भाषाएँ बोल सकता हूँ।", "Chinese", "Vivian", "Speak warmly and clearly"],
                ["Good morning! Have a wonderful day ahead.", "English", "Ryan", "Very cheerful and energetic"],
            ],
            inputs=[text_input, language_dropdown, speaker_dropdown, instruct_input],
        )
        
        # Event handler
        generate_btn.click(
            fn=generate_speech,
            inputs=[text_input, language_dropdown, speaker_dropdown, instruct_input],
            outputs=[audio_output, status_output]
        )
        
        # Info section
        with gr.Accordion("ℹ️ Information", open=False):
            gr.Markdown(
                f"""
                **Model**: Qwen3-TTS-12Hz-0.6B-CustomVoice  
                **Device**: {device if device else "Loading..."}  
                
                **Tips**:
                - Select "Auto" for automatic language detection
                - Use voice instructions to control tone, emotion, and style
                - Different speakers have different native languages for best quality
                - The model supports multiple languages including English, Chinese, and more
                """
            )
    
    return app

if __name__ == "__main__":
    print("Starting Qwen 3 TTS Web Interface...")
    print("Loading model (this may take a moment)...")
    
    # Pre-load the model
    load_model()
    
    # Create and launch the UI
    app = create_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True to get a public URL
        show_error=True
    )
