"""Transcription hook implementation."""

import asyncio
import logging
from typing import Callable, Optional, Dict, Any

from .base import BaseHook
from ..types import AudioChunk
from .transcription_providers import TranscriptionProvider


logger = logging.getLogger(__name__)


class TranscriptionHook(BaseHook):
    """Hook for transcribing audio chunks.
    
    Supports multiple transcription providers and includes
    confidence filtering and result callbacks.
    """
    
    def __init__(self, 
                 provider: TranscriptionProvider,
                 min_confidence: float = 0.0,
                 transcribe_complete_only: bool = True,
                 result_callback: Optional[Callable[[str, AudioChunk], None]] = None):
        """Initialize the transcription hook.
        
        Args:
            provider: Transcription provider to use
            min_confidence: Minimum confidence threshold (0.0-1.0)
            transcribe_complete_only: Only transcribe complete utterances
            result_callback: Optional callback for transcription results
        """
        super().__init__("TranscriptionHook")
        
        self.provider = provider
        self.min_confidence = min_confidence
        self.transcribe_complete_only = transcribe_complete_only
        self.result_callback = result_callback
        
        # Statistics
        self._transcriptions_completed = 0
        self._transcriptions_failed = 0
        self._total_audio_duration_ms = 0
        self._transcription_queue = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task] = None
        self._is_running = False
        
    async def initialize(self) -> None:
        """Initialize the transcription hook."""
        try:
            # Initialize provider if it has an initialize method
            if hasattr(self.provider, 'initialize'):
                await self.provider.initialize()
                
            # Start worker task
            self._is_running = True
            self._worker_task = asyncio.create_task(self._transcription_worker())
            
            logger.info(f"TranscriptionHook initialized with {type(self.provider).__name__}")
            
        except Exception as e:
            logger.error(f"Failed to initialize TranscriptionHook: {e}")
            raise
            
    async def on_chunk_ready(self, chunk: AudioChunk) -> None:
        """Queue audio chunk for transcription.
        
        Args:
            chunk: Audio chunk to transcribe
        """
        if not self.is_enabled or not self._is_running:
            return
            
        # Skip incomplete chunks if configured
        if self.transcribe_complete_only and not chunk.is_complete:
            logger.debug(f"Skipping incomplete chunk for user {chunk.user_name}")
            return
            
        # Skip very short chunks (likely noise)
        if chunk.duration_ms < 500:  # Less than 500ms
            logger.debug(f"Skipping short chunk ({chunk.duration_ms}ms) for {chunk.user_name}")
            return
            
        try:
            # Add to transcription queue
            await self._transcription_queue.put(chunk)
            logger.debug(f"Queued chunk for transcription: {chunk.user_name} ({chunk.duration_ms}ms)")
            
        except Exception as e:
            logger.error(f"Failed to queue chunk for transcription: {e}")
            
    async def _transcription_worker(self) -> None:
        """Background worker for processing transcription queue."""
        logger.info("Transcription worker started")
        
        while self._is_running:
            try:
                # Wait for next chunk with timeout
                chunk = await asyncio.wait_for(
                    self._transcription_queue.get(), 
                    timeout=1.0
                )
                
                await self._process_transcription(chunk)
                
            except asyncio.TimeoutError:
                # Timeout is normal, just continue
                continue
            except Exception as e:
                logger.error(f"Error in transcription worker: {e}")
                await asyncio.sleep(1)  # Brief pause before retrying
                
        logger.info("Transcription worker stopped")
        
    async def _process_transcription(self, chunk: AudioChunk) -> None:
        """Process a single transcription.
        
        Args:
            chunk: Audio chunk to transcribe
        """
        try:
            start_time = asyncio.get_event_loop().time()
            
            # Perform transcription
            text = await self.provider.transcribe(chunk)
            
            processing_time = asyncio.get_event_loop().time() - start_time
            
            # Update statistics
            if text.strip():
                self._transcriptions_completed += 1
                self._total_audio_duration_ms += chunk.duration_ms
                
                logger.info(
                    f"Transcribed {chunk.user_name} ({chunk.duration_ms}ms, "
                    f"{processing_time:.1f}s): '{text}'"
                )
                
                # Call result callback if provided
                if self.result_callback:
                    try:
                        await self._call_result_callback(text, chunk)
                    except Exception as e:
                        logger.error(f"Result callback failed: {e}")
            else:
                logger.debug(f"Empty transcription for {chunk.user_name}")
                
        except Exception as e:
            self._transcriptions_failed += 1
            logger.error(f"Transcription failed for {chunk.user_name}: {e}")
            
    async def _call_result_callback(self, text: str, chunk: AudioChunk) -> None:
        """Call the result callback.
        
        Args:
            text: Transcribed text
            chunk: Original audio chunk
        """
        if asyncio.iscoroutinefunction(self.result_callback):
            await self.result_callback(text, chunk)
        else:
            self.result_callback(text, chunk)
            
    async def on_speaking_start(self, user_id: int, user_name: str) -> None:
        """Handle speaking start event.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        if self.is_enabled:
            logger.debug(f"User {user_name} started speaking")
            
    async def on_speaking_stop(self, user_id: int, user_name: str) -> None:
        """Handle speaking stop event.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        if self.is_enabled:
            logger.debug(f"User {user_name} stopped speaking")
            
    def get_statistics(self) -> Dict[str, Any]:
        """Get transcription statistics.
        
        Returns:
            Dictionary with transcription statistics
        """
        return {
            "transcriptions_completed": self._transcriptions_completed,
            "transcriptions_failed": self._transcriptions_failed,
            "total_audio_duration_ms": self._total_audio_duration_ms,
            "total_audio_duration_minutes": self._total_audio_duration_ms / 60000,
            "queue_size": self._transcription_queue.qsize(),
            "provider": type(self.provider).__name__,
            "min_confidence": self.min_confidence,
            "transcribe_complete_only": self.transcribe_complete_only
        }
        
    async def cleanup(self) -> None:
        """Cleanup transcription resources."""
        try:
            # Stop worker
            self._is_running = False
            
            if self._worker_task and not self._worker_task.done():
                self._worker_task.cancel()
                try:
                    await self._worker_task
                except asyncio.CancelledError:
                    pass
                    
            # Cleanup provider
            await self.provider.cleanup()
            
            # Log statistics
            stats = self.get_statistics()
            logger.info(
                f"TranscriptionHook cleanup - Completed {stats['transcriptions_completed']} "
                f"transcriptions, {stats['total_audio_duration_minutes']:.1f} minutes total"
            )
            
        except Exception as e:
            logger.error(f"Error during TranscriptionHook cleanup: {e}")
            
    def __str__(self) -> str:
        """String representation."""
        return (
            f"TranscriptionHook(provider={type(self.provider).__name__}, "
            f"completed={self._transcriptions_completed}, enabled={self.is_enabled})"
        )
