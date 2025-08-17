"""Type definitions for Discord Voice Client."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol, Union

import numpy as np
from pydantic import BaseModel, Field


class VoiceEvent(str, Enum):
    """Voice event types."""
    SPEAKING_START = "speaking_start"
    SPEAKING_STOP = "speaking_stop"
    USER_JOIN = "user_join"
    USER_LEAVE = "user_leave"
    CHUNK_READY = "chunk_ready"
    SILENCE_DETECTED = "silence_detected"


class AudioFormat(BaseModel):
    """Audio format specification."""
    sample_rate: int = Field(default=48000, description="Sample rate in Hz")
    channels: int = Field(default=2, description="Number of channels")
    bit_depth: int = Field(default=16, description="Bit depth")
    frame_size_ms: int = Field(default=20, description="Frame size in milliseconds")
    
    @property
    def frame_size_samples(self) -> int:
        """Frame size in samples."""
        return int(self.sample_rate * self.frame_size_ms / 1000)


class AudioChunk(BaseModel):
    """Audio chunk with metadata."""
    user_id: int = Field(description="Discord user ID")
    user_name: str = Field(description="Discord username")
    audio_data: bytes = Field(description="Raw audio data")
    timestamp: datetime = Field(description="Chunk timestamp")
    duration_ms: int = Field(description="Duration in milliseconds")
    sample_rate: int = Field(description="Sample rate")
    channels: int = Field(description="Number of channels")
    is_complete: bool = Field(default=False, description="Whether this is a complete utterance")
    silence_duration_ms: int = Field(default=0, description="Silence duration before this chunk")
    
    class Config:
        arbitrary_types_allowed = True


class VADConfig(BaseModel):
    """Voice Activity Detection configuration."""
    vad_type: str = Field(default="silero", description="VAD implementation type")
    sensitivity: float = Field(default=0.5, description="VAD sensitivity threshold")
    min_speech_duration_ms: int = Field(default=250, description="Minimum speech duration")
    min_silence_duration_ms: int = Field(default=500, description="Minimum silence for chunk end")
    max_chunk_duration_ms: int = Field(default=30000, description="Maximum chunk duration")
    frame_duration_ms: int = Field(default=30, description="VAD frame duration")
    
    # Silero-specific configuration
    silero_threshold: float = Field(default=0.5, description="Silero VAD threshold")
    silero_model_path: Optional[str] = Field(default=None, description="Path to Silero model file")
    silero_use_onnx: bool = Field(default=False, description="Use ONNX runtime instead of PyTorch")
    
    # WebRTC-specific configuration (for fallback)
    webrtc_aggressiveness: int = Field(default=3, description="WebRTC VAD aggressiveness (0-3)")
    webrtc_frame_duration_ms: int = Field(default=30, description="WebRTC frame duration (10, 20, or 30ms)")


class ClientConfig(BaseModel):
    """Discord Voice Client configuration."""
    bot_token: str = Field(description="Discord bot token")
    guild_id: int = Field(description="Discord guild (server) ID")
    channel_id: int = Field(description="Discord voice channel ID")
    audio_format: AudioFormat = Field(default_factory=AudioFormat)
    vad_config: VADConfig = Field(default_factory=VADConfig)
    enable_file_export: bool = Field(default=True, description="Enable file export")
    export_directory: str = Field(default="./audio_exports", description="Export directory")
    max_concurrent_users: int = Field(default=10, description="Max concurrent users to track")
    

class VADProcessor(Protocol):
    """Voice Activity Detection processor protocol."""
    
    async def initialize(self) -> None:
        """Initialize the VAD processor."""
        ...
    
    async def process_frame(self, audio_frame: np.ndarray) -> bool:
        """Process audio frame and return whether speech is detected."""
        ...
    
    async def cleanup(self) -> None:
        """Cleanup resources."""
        ...


class AudioHook(ABC):
    """Base class for audio processing hooks."""
    
    @abstractmethod
    async def on_chunk_ready(self, chunk: AudioChunk) -> None:
        """Called when an audio chunk is ready for processing."""
        pass
    
    @abstractmethod
    async def on_speaking_start(self, user_id: int, user_name: str) -> None:
        """Called when a user starts speaking."""
        pass
    
    @abstractmethod
    async def on_speaking_stop(self, user_id: int, user_name: str) -> None:
        """Called when a user stops speaking."""
        pass
    
    async def cleanup(self) -> None:
        """Cleanup hook resources."""
        pass


HookCallback = Callable[[VoiceEvent, Dict[str, Any]], None]
AsyncHookCallback = Callable[[VoiceEvent, Dict[str, Any]], asyncio.Future[None]]
