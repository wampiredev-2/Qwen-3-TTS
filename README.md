# Qwen 3 TTS - Text to Speech Web Interface

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wampiredev-2/Qwen-3-TTSi/blob/main/colab_qwen_tts.ipynb)

A user-friendly web interface for **Qwen 3 TTS** (Text-to-Speech) using Gradio. Generate natural-sounding speech in multiple languages with customizable voices and styles.

## Quick Start

### Option 1: Google Colab (No Setup Required)

Click the badge above to run in Google Colab with free GPU access! The notebook will:
- Install all dependencies automatically
- Launch a public Gradio interface
- Provide a shareable URL

### Option 2: Local Installation

## Features

🎤 **Multiple Voice Options** - Choose from various speaker voices  
🌍 **Multi-language Support** - English, Chinese, Hindi, and more  
🎨 **Voice Customization** - Control tone, emotion, and speaking style  
🖥️ **Web Interface** - Easy-to-use Gradio UI, no coding required  
⚡ **Fast Inference** - Uses the optimized 0.6B parameter model  

## Installation

### Prerequisites
- Python 3.11+
- `uv` package manager (recommended)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/wampiredev-2/Qwen-3-TTSi.git
   cd Qwen-3-TTSi
   ```

2. **Create virtual environment and install dependencies**
   ```bash
   uv venv
   .\.venv\Scripts\activate  # Windows
   # source .venv/bin/activate  # Linux/Mac
   
   uv pip install qwen-tts
   ```

## Usage

### Web Interface (Recommended)

Launch the interactive Gradio web UI:
```bash
python gradio_app.py
```

Then open **http://localhost:7860** in your browser.

### Command-Line Demo

Generate speech samples programmatically:
```bash
python demo_tts.py
```

This will create `output_english.wav` and `output_hindi.wav` files.

## Examples

```python
from qwen_tts import Qwen3TTSModel
import torch

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="cuda:0",
    dtype=torch.bfloat16,
)

wavs, sr = model.generate_custom_voice(
    text="Hello! Welcome to Qwen 3 TTS.",
    language="English",
    speaker="Ryan",
    instruct="Speak in a friendly tone."
)
```

## Project Structure

```
.
├── gradio_app.py       # Gradio web interface
├── demo_tts.py         # Command-line demo script
├── example_usage.py    # Basic usage example
└── README.md           # This file
```

## Configuration

### Available Speakers
The model includes multiple speakers like Ryan, Emma, Vivian, and more. Use the web interface to explore all available voices.

### Supported Languages
- English
- Chinese
- Hindi (via Chinese language model)
- Auto-detection

## Requirements

- qwen-tts
- torch
- gradio
- soundfile

## License

This project uses the Qwen 3 TTS model. Please refer to the [official Qwen 3 TTS repository](https://github.com/QwenLM/Qwen3-TTS) for model license information.

## Credits

- **Model**: [Qwen 3 TTS](https://github.com/QwenLM/Qwen3-TTS) by Alibaba Cloud Qwen Team
- **Interface**: Built with [Gradio](https://gradio.app/)

## Troubleshooting

### CUDA/GPU Issues
If you don't have CUDA available, the model will automatically fall back to CPU. This is slower but works fine for testing.

### Flash Attention Warning
You may see warnings about `flash-attn`. This is optional and the model works fine without it.

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.
