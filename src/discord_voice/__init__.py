"""Discord Voice Client - Intelligent audio capture and transcription hooks.

A modular Discord voice client that provides:
- Individual speaker stream separation
- Intelligent voice activity detection
- Event-driven audio chunking
- Transcription service hooks
- Agentic process integration
"""

from .client import DiscordVoiceClient
from .audio import AudioChunk, AudioStreamManager
from .vad import VADProcessor, SileroVAD, WebRTCVAD
from .hooks import TranscriptionHook, FileExportHook, AgentHook

__version__ = "0.1.0"
__all__ = [
    "DiscordVoiceClient",
    "AudioChunk",
    "AudioStreamManager",
    "VADProcessor",
    "SileroVAD",
    "WebRTCVAD",
    "TranscriptionHook",
    "FileExportHook",
    "AgentHook",
]
