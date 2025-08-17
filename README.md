# Discord Voice Client

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Development Status](https://img.shields.io/badge/status-alpha-orange.svg)](https://github.com/yourusername/discord-voice-client)

An intelligent Discord voice client with individual speaker stream separation, voice activity detection, and event-driven audio chunking for transcription and agentic process integration.

## ✨ Features

- **Individual Speaker Separation** - Separate audio streams for each Discord user
- **Intelligent Voice Activity Detection** - Neural (Silero) and traditional (WebRTC) VAD options
- **Event-Driven Architecture** - Real-time callbacks for speaking events and audio chunks
- **Smart Audio Chunking** - Automatic chunk completion based on silence detection
- **Extensible Hook System** - Plugin architecture for transcription services and agents
- **Production Ready** - Async-first design with proper error handling and resource management
- **Type Safe** - Full type annotations with Pydantic validation

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/discord-voice-client.git
cd discord-voice-client

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Basic Usage

```python
import asyncio
from discord_voice import DiscordVoiceClient, ClientConfig

async def on_chunk_ready(chunk):
    print(f"Audio chunk from {chunk.user_name}: {chunk.duration_ms}ms")
    # Process chunk (transcribe, save, etc.)

async def main():
    config = ClientConfig(
        bot_token="your_bot_token",
        guild_id=123456789,
        channel_id=987654321
    )
    
    client = DiscordVoiceClient(config)
    client.add_chunk_callback(on_chunk_ready)
    
    await client.start()
    # Client runs until stopped
    
if __name__ == "__main__":
    asyncio.run(main())
```

## 🏗️ Architecture

### Core Components

- **DiscordVoiceClient** - Main client orchestrating all components
- **AudioStreamManager** - Manages multiple user audio streams
- **VAD Processors** - Voice activity detection (Silero, WebRTC)
- **Audio Hooks** - Extensible processing pipeline
- **Audio Chunks** - Rich metadata with audio data

### Audio Processing Pipeline

```mermaid
graph LR
    A[Discord Audio] --> B[AudioStreamManager]
    B --> C[VAD Processor]
    C --> D[Audio Chunking]
    D --> E[Hook System]
    E --> F[Transcription]
    E --> G[File Export]
    E --> H[Agent Integration]
```

## 🎛️ Configuration

### Basic Configuration

```python
from discord_voice import ClientConfig, VADConfig, AudioFormat

config = ClientConfig(
    bot_token="your_bot_token",
    guild_id=123456789,
    channel_id=987654321,
    
    # Audio settings
    audio_format=AudioFormat(
        sample_rate=48000,
        channels=2,
        frame_size_ms=20
    ),
    
    # VAD settings
    vad_config=VADConfig(
        vad_type="silero",  # or "webrtc"
        sensitivity=0.5,
        min_speech_duration_ms=250,
        min_silence_duration_ms=500,
        max_chunk_duration_ms=30000
    ),
    
    # Export settings
    enable_file_export=True,
    export_directory="./audio_exports"
)
```

### VAD Options

#### Silero VAD (Neural Network)
```python
vad_config = VADConfig(
    vad_type="silero",
    sensitivity=0.5,  # 0.0 (most sensitive) to 1.0 (least sensitive)
)
```

#### WebRTC VAD (Traditional)
```python
vad_config = VADConfig(
    vad_type="webrtc",
    sensitivity=0.5,  # Maps to WebRTC aggressiveness levels
)
```

## 🔌 Hooks and Extensions

### File Export Hook
```python
from discord_voice.hooks import FileExportHook

export_hook = FileExportHook(
    output_directory="./recordings",
    format="wav",
    include_metadata=True
)
client.add_hook(export_hook)
```

### Transcription Hook
```python
from discord_voice.hooks import TranscriptionHook

transcription_hook = TranscriptionHook(
    service="whisper",  # or "google", "azure", etc.
    api_key="your_api_key"
)
client.add_hook(transcription_hook)
```

### Custom Hook
```python
from discord_voice.hooks import AudioHook

class CustomHook(AudioHook):
    async def on_chunk_ready(self, chunk):
        # Your custom processing
        print(f"Processing {chunk.user_name}: {chunk.duration_ms}ms")
        
    async def on_speaking_start(self, user_id, user_name):
        print(f"{user_name} started speaking")
        
    async def on_speaking_stop(self, user_id, user_name):
        print(f"{user_name} stopped speaking")

client.add_hook(CustomHook())
```

## 🧪 Development Status

**Current Version**: 0.1.0 (Alpha)  
**Progress**: ~35% complete

### ✅ Completed
- Core audio processing pipeline
- Multi-user stream management
- Audio chunk utilities
- Type system and protocols
- Basic VAD integration

### 🚧 In Progress
- VAD processor implementations
- Hook system
- Main client integration
- Testing framework

### 📋 Planned
- Transcription service integrations
- Agent communication protocols
- Performance optimizations
- Documentation and examples

## 📋 Requirements

- Python 3.9+
- Discord bot token with voice permissions
- PyTorch (for Silero VAD)
- See `requirements.txt` for full dependency list

## 🤝 Contributing

This project is in active development. Contributions welcome!

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🔗 Links

- [Documentation](docs/) (Coming soon)
- [Examples](examples/) (Coming soon)
- [Issue Tracker](https://github.com/yourusername/discord-voice-client/issues)

---

**Note**: This project is in alpha development. APIs may change between versions.
