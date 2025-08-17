"""Audio stream management for Discord voice channels."""

import asyncio
import logging
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set

import numpy as np
from discord import Member, User
from discord.ext.voice_recv import AudioSink, VoiceRecvClient

from ..types import AudioChunk, AudioFormat, ClientConfig, VADProcessor, VoiceEvent
from .processor import AudioProcessor

logger = logging.getLogger(__name__)


class UserAudioBuffer:
    """Buffer for managing audio data from a single user."""
    
    def __init__(self, user_id: int, user_name: str, config: ClientConfig):
        self.user_id = user_id
        self.user_name = user_name
        self.config = config
        self.audio_buffer = deque(maxlen=1000)  # Limit buffer size
        self.is_speaking = False
        self.last_speech_time: Optional[datetime] = None
        self.current_chunk_start: Optional[datetime] = None
        self.silence_start: Optional[datetime] = None
        self.accumulated_audio = bytearray()
        
    def add_audio_frame(self, audio_data: bytes, timestamp: datetime) -> None:
        """Add audio frame to buffer."""
        self.audio_buffer.append((audio_data, timestamp))
        
    def start_speaking(self, timestamp: datetime) -> None:
        """Mark user as speaking."""
        if not self.is_speaking:
            self.is_speaking = True
            self.current_chunk_start = timestamp
            self.silence_start = None
            logger.debug(f"User {self.user_name} started speaking at {timestamp}")
            
    def stop_speaking(self, timestamp: datetime) -> Optional[AudioChunk]:
        """Mark user as stopped speaking and return completed chunk if ready."""
        if self.is_speaking:
            self.is_speaking = False
            self.last_speech_time = timestamp
            
            # Calculate silence duration if we have a previous chunk
            silence_duration_ms = 0
            if self.silence_start:
                silence_duration_ms = int((timestamp - self.silence_start).total_seconds() * 1000)
            
            # Create chunk from accumulated audio
            if self.accumulated_audio and self.current_chunk_start:
                chunk = AudioChunk(
                    user_id=self.user_id,
                    user_name=self.user_name,
                    audio_data=bytes(self.accumulated_audio),
                    timestamp=self.current_chunk_start,
                    duration_ms=int((timestamp - self.current_chunk_start).total_seconds() * 1000),
                    sample_rate=self.config.audio_format.sample_rate,
                    channels=self.config.audio_format.channels,
                    is_complete=True,
                    silence_duration_ms=silence_duration_ms
                )
                
                # Reset for next chunk
                self.accumulated_audio.clear()
                self.silence_start = timestamp
                
                logger.debug(f"User {self.user_name} stopped speaking, chunk duration: {chunk.duration_ms}ms")
                return chunk
                
        return None
    
    def add_to_current_chunk(self, audio_data: bytes) -> None:
        """Add audio data to current chunk being built."""
        if self.is_speaking:
            self.accumulated_audio.extend(audio_data)
    
    def should_force_chunk(self) -> bool:
        """Check if current chunk should be force-completed due to length."""
        if not self.current_chunk_start or not self.is_speaking:
            return False
            
        duration = datetime.now() - self.current_chunk_start
        return duration.total_seconds() * 1000 > self.config.vad_config.max_chunk_duration_ms


class DiscordAudioSink(AudioSink):
    """Custom AudioSink for receiving Discord voice data."""
    
    def __init__(self, audio_manager: 'AudioStreamManager'):
        super().__init__()
        self.audio_manager = audio_manager
        
    def write(self, user: Union[Member, User], data: bytes) -> None:
        """Called when audio data is received from a user."""
        asyncio.create_task(self.audio_manager._process_audio_frame(user, data))
        
    def cleanup(self) -> None:
        """Cleanup sink resources."""
        pass


class AudioStreamManager:
    """Manages audio streams from multiple Discord users."""
    
    def __init__(self, config: ClientConfig, vad_processor: VADProcessor):
        self.config = config
        self.vad_processor = vad_processor
        self.audio_processor = AudioProcessor(config.audio_format)
        
        # User management
        self.user_buffers: Dict[int, UserAudioBuffer] = {}
        self.active_users: Set[int] = set()
        
        # Event callbacks
        self.chunk_callbacks: List[callable] = []
        self.event_callbacks: List[callable] = []
        
        # Voice client
        self.voice_client: Optional[VoiceRecvClient] = None
        self.audio_sink: Optional[DiscordAudioSink] = None
        
        # Processing tasks
        self._processing_tasks: Set[asyncio.Task] = set()
        self._shutdown_event = asyncio.Event()
        
        logger.info("AudioStreamManager initialized")
        
    async def start(self, voice_client: VoiceRecvClient) -> None:
        """Start audio stream management."""
        self.voice_client = voice_client
        self.audio_sink = DiscordAudioSink(self)
        
        # Start recording with our custom sink
        voice_client.start_recording(self.audio_sink)
        
        # Start background processing tasks
        self._start_background_tasks()
        
        logger.info("Audio stream management started")
        
    async def stop(self) -> None:
        """Stop audio stream management and cleanup."""
        self._shutdown_event.set()
        
        # Stop recording
        if self.voice_client:
            self.voice_client.stop_recording()
            
        # Cancel all processing tasks
        for task in self._processing_tasks:
            task.cancel()
            
        # Wait for tasks to complete
        if self._processing_tasks:
            await asyncio.gather(*self._processing_tasks, return_exceptions=True)
            
        # Cleanup VAD processor
        await self.vad_processor.cleanup()
        
        logger.info("Audio stream management stopped")
        
    def add_chunk_callback(self, callback: callable) -> None:
        """Add callback for when audio chunks are ready."""
        self.chunk_callbacks.append(callback)
        
    def add_event_callback(self, callback: callable) -> None:
        """Add callback for voice events."""
        self.event_callbacks.append(callback)
        
    async def _process_audio_frame(self, user: Union[Member, User], audio_data: bytes) -> None:
        """Process incoming audio frame from a user."""
        user_id = user.id
        user_name = user.display_name if hasattr(user, 'display_name') else user.name
        timestamp = datetime.now()
        
        # Ensure user buffer exists
        if user_id not in self.user_buffers:
            self.user_buffers[user_id] = UserAudioBuffer(user_id, user_name, self.config)
            await self._emit_event(VoiceEvent.USER_JOIN, {
                'user_id': user_id,
                'user_name': user_name,
                'timestamp': timestamp
            })
            
        user_buffer = self.user_buffers[user_id]
        
        # Convert audio data to numpy array for VAD processing
        try:
            audio_array = self.audio_processor.bytes_to_numpy(audio_data)
            is_speech = await self.vad_processor.process_frame(audio_array)
            
            # Handle speaking state changes
            if is_speech and not user_buffer.is_speaking:
                user_buffer.start_speaking(timestamp)
                await self._emit_event(VoiceEvent.SPEAKING_START, {
                    'user_id': user_id,
                    'user_name': user_name,
                    'timestamp': timestamp
                })
                
            elif not is_speech and user_buffer.is_speaking:
                # Check if we should stop (silence duration threshold)
                if user_buffer.silence_start is None:
                    user_buffer.silence_start = timestamp
                else:
                    silence_duration = (timestamp - user_buffer.silence_start).total_seconds() * 1000
                    if silence_duration >= self.config.vad_config.min_silence_duration_ms:
                        chunk = user_buffer.stop_speaking(timestamp)
                        if chunk:
                            await self._process_completed_chunk(chunk)
                            
                        await self._emit_event(VoiceEvent.SPEAKING_STOP, {
                            'user_id': user_id,
                            'user_name': user_name,
                            'timestamp': timestamp
                        })
                        
            # Add audio to current chunk if speaking
            if user_buffer.is_speaking:
                user_buffer.add_to_current_chunk(audio_data)
                user_buffer.silence_start = None  # Reset silence tracking
                
                # Check for forced chunk completion
                if user_buffer.should_force_chunk():
                    chunk = user_buffer.stop_speaking(timestamp)
                    if chunk:
                        chunk.is_complete = False  # Mark as incomplete (forced)
                        await self._process_completed_chunk(chunk)
                    user_buffer.start_speaking(timestamp)  # Restart for next chunk
                    
        except Exception as e:
            logger.error(f"Error processing audio frame from {user_name}: {e}")
            
    async def _process_completed_chunk(self, chunk: AudioChunk) -> None:
        """Process a completed audio chunk."""
        logger.debug(f"Processing completed chunk from {chunk.user_name}: {chunk.duration_ms}ms")
        
        # Notify all chunk callbacks
        for callback in self.chunk_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(chunk)
                else:
                    callback(chunk)
            except Exception as e:
                logger.error(f"Error in chunk callback: {e}")
                
        await self._emit_event(VoiceEvent.CHUNK_READY, {
            'chunk': chunk,
            'user_id': chunk.user_id,
            'user_name': chunk.user_name,
            'duration_ms': chunk.duration_ms
        })
        
    async def _emit_event(self, event: VoiceEvent, data: dict) -> None:
        """Emit a voice event to all callbacks."""
        for callback in self.event_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event, data)
                else:
                    callback(event, data)
            except Exception as e:
                logger.error(f"Error in event callback: {e}")
                
    def _start_background_tasks(self) -> None:
        """Start background processing tasks."""
        # Task for handling inactive users cleanup
        cleanup_task = asyncio.create_task(self._cleanup_inactive_users())
        self._processing_tasks.add(cleanup_task)
        cleanup_task.add_done_callback(self._processing_tasks.discard)
        
    async def _cleanup_inactive_users(self) -> None:
        """Background task to cleanup inactive user buffers."""
        while not self._shutdown_event.is_set():
            try:
                current_time = datetime.now()
                inactive_threshold = timedelta(minutes=5)  # 5 minutes of inactivity
                
                users_to_remove = []
                for user_id, buffer in self.user_buffers.items():
                    if (buffer.last_speech_time and 
                        current_time - buffer.last_speech_time > inactive_threshold and
                        not buffer.is_speaking):
                        users_to_remove.append(user_id)
                        
                for user_id in users_to_remove:
                    buffer = self.user_buffers.pop(user_id)
                    await self._emit_event(VoiceEvent.USER_LEAVE, {
                        'user_id': user_id,
                        'user_name': buffer.user_name,
                        'timestamp': current_time
                    })
                    logger.debug(f"Cleaned up inactive user: {buffer.user_name}")
                    
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in cleanup task: {e}")
                await asyncio.sleep(30)
