# Voice Command System

A complete voice command processing system that converts Portuguese instructions into structured movement commands for games using AI-powered speech-to-text and natural language parsing.

## 🎯 Features

- **Audio Recording**: Captures audio from the system's default input device
- **Transcription**: Converts audio to text using Whisper
- **Command Parsing**: Interprets natural language into structured JSON commands
- **Sync & Async Support**: Both blocking and non-blocking processing modes

## 📋 Requirements

### Python Dependencies
```bash
pip install sounddevice scipy numpy requests faster-whisper
```

### External Services
- **Ollama**: For the language model (command parsing)
  - Installation: https://ollama.ai
  - Start: `ollama serve`
  - Default model: `ollama pull llama3:latest`

- **Whisper**: Included via `faster-whisper`

## 🚀 Installation

1. Clone or copy the files:
```
audio_processor.py
command_parser.py
example_usage.py
```

2. Install dependencies:
```bash
pip install sounddevice scipy numpy requests faster-whisper
```

3. Start Ollama (in another terminal):
```bash
ollama serve
```

4. Run the examples:
```bash
python example_usage.py
```

## 📖 Usage Examples

### 1. Direct Text Parsing (no microphone needed)

```python
from command_parser import CommandParser

parser = CommandParser()

# Synchronous parsing
commands = parser.parse("suba cinco passos")
print(commands)  # [{"U": 5}]

# Asynchronous parsing
def on_complete(commands, error):
    if error:
        print(f"Error: {error}")
    else:
        print(f"Commands: {commands}")

parser.parse_async("vire à direita três vezes", on_complete)
```

### 2. Audio Transcription

```python
from audio_processor import AudioProcessor

processor = AudioProcessor(output_filepath="./audio.wav")

# Record
processor.start()
input("Speak now...")
processor.stop()

# Transcribe
def on_transcription_complete(text, error):
    if error:
        print(f"Transcription error: {error}")
    else:
        print(f"Text: {text}")

processor.transcribe_async(
    model_size="small",
    device="cpu",
    language="pt",
    on_complete=on_transcription_complete
)
```

### 3. Complete Pipeline

```python
from example_usage import VoiceCommandSystem

system = VoiceCommandSystem()

# Execute complete workflow
try:
    result = system.execute_command_workflow()
    system.display_results(result)
except Exception as e:
    print(f"Error: {e}")
```

## 🎮 Supported Input Formats

The system recognizes various Portuguese instruction formats:

### Directions
- **Up**: "cima", "para cima", "pra cima", "subir", "sobe", "suba", "acima", "norte", "up"
- **Down**: "baixo", "para baixo", "pra baixo", "descer", "desce", "desça", "abaixo", "sul", "down"
- **Left**: "esquerda", "para a esquerda", "pra esquerda", "à esquerda", "oeste", "left"
- **Right**: "direita", "para a direita", "pra direita", "à direita", "leste", "right"

### Quantities
- Digits: "1", "2", "3", "10", "20"
- Written: "um", "dois", "três", "dez"
- Expressions: "uma vez", "duas vezes", "três vezes"
- Implicit: no quantity = 1

### Input Examples
```
"suba cinco passos"
"vire para a direita três vezes"
"desça dois e vire à esquerda"
"pra cima dez, depois pra direita cinco"
"um para norte, dois para oeste"
"três vezes à esquerda"
```

### Output JSON
```json
[
  {"U": 5},
  {"R": 3},
  {"D": 2},
  {"L": 1}
]
```

## 🔧 Configuration

### AudioProcessor
```python
from audio_processor import AudioProcessor

processor = AudioProcessor(
    output_filepath="./my_audio.wav",  # Output file path
    sample_rate=44100,                  # Sample rate in Hz
    num_channels=1                      # Channels (1=mono, 2=stereo)
)
```

### CommandParser
```python
from command_parser import CommandParser

parser = CommandParser(
    ollama_url="http://localhost:11434/api/chat",  # Ollama URL
    model_name="llama3:latest",                     # Model name
    timeout=60                                      # Timeout in seconds
)
```

### VoiceCommandSystem
```python
from example_usage import VoiceCommandSystem

system = VoiceCommandSystem(
    audio_output_dir="./assets/audio",  # Audio directory
    whisper_model="small",               # Whisper model size
    ollama_url="http://localhost:11434/api/chat",
    ollama_model="llama3:latest"
)
```

## 📊 Logging

The system uses Python's `logging` module. Configure as needed:

```python
import logging

# DEBUG: detailed messages
# INFO: important events
# WARNING: warnings
# ERROR: errors

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
```

## ⚠️ Error Handling

### Custom Exceptions

```python
from command_parser import (
    CommandParseError,
    OllamaConnectionError
)

try:
    commands = parser.parse("suba cinco")
except OllamaConnectionError:
    print("Ollama is not available")
except CommandParseError:
    print("Failed to parse commands")
except Exception as e:
    print(f"Unknown error: {e}")
```

## 🔍 Troubleshooting

### Ollama connection fails
```
Solution: Make sure Ollama is running
$ ollama serve
```

### Model not found
```
Solution: Download the required model
$ ollama pull llama3:latest
```

### Microphone not working
```
Solution: Check permissions and default device
import sounddevice as sd
print(sd.query_devices())
```

### Whisper is too slow
```
Solution: Use a smaller model or switch to GPU
processor.transcribe_async(
    model_size="tiny",  # or "base", "small", "medium", "large"
    device="cuda"       # if you have NVIDIA GPU
)
```

## 📝 File Structure

```
project/
├── audio_processor.py      # Audio recording and transcription
├── command_parser.py       # Command parsing class
├── example_usage.py        # Examples and main application
├── README.md              # This file
└── assets/
    └── audio/             # Recorded audio (auto-created)
        └── command_audio.wav
```

## 🎓 Architecture

### AudioProcessor
- Records audio in real-time from microphone
- Saves to WAV file
- Transcribes using Faster Whisper
- Robust error handling and logging

### CommandParser
- Sends text to Ollama
- Processes JSON response
- Converts natural language to structured commands
- Comprehensive error handling

### VoiceCommandSystem
- Orchestrates the complete workflow
- Integrates AudioProcessor + CommandParser
- Provides high-level interface

## 🚦 Operation Flow

```
Voice Input
    ↓
Recording (AudioProcessor.start/stop)
    ↓
Transcription (Whisper)
    ↓
Parsing (Ollama + CommandParser)
    ↓
Output: JSON Commands
```

## 📦 Dependencies Detail

| Package | Version | Purpose |
|---------|---------|---------|
| sounddevice | >=0.4.5 | Audio capture |
| scipy | >=1.8.0 | WAV file writing |
| numpy | >=1.20.0 | Array processing |
| requests | >=2.28.0 | HTTP requests to Ollama |
| faster-whisper | >=0.7.0 | Audio transcription |

## 🤝 Contributing

Suggested improvements for expansion:
- [ ] Multi-language support
- [ ] Model caching
- [ ] GUI interface
- [ ] Command history
- [ ] Automated testing
- [ ] Performance metrics

## 📄 License

MIT License

## 🆘 Support

For issues or questions:
1. Check the Troubleshooting section above
2. Review logs (DEBUG level)
3. Test individual examples
4. Verify all dependencies

---

**Built with ❤️ for voice command processing**
