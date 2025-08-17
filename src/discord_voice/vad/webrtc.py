"""WebRTC VAD implementation for lightweight speech detection."""

import logging
from typing import Optional

import numpy as np
import webrtcvad

from ..types import VADConfig, VADProcessor
from .base import BaseVAD

logger = logging.getLogger(__name__)


class WebRTCVAD(BaseVAD):
    """Lightweight VAD using WebRTC algorithm.
    
    WebRTC VAD provides fast, lightweight voice activity detection using
    traditional signal processing techniques. It's perfect as a fallback
    or for resource-constrained environments.
    
    Features:
    - Ultra-low latency (<0.1ms per frame)
    - Minimal memory footprint (~1MB)
    - No dependencies on ML frameworks
    - Battle-tested in production
    - CPU-only processing
    """
    
    def __init__(self, config: VADConfig):
        super().__init__(config)
        self.vad: Optional[webrtcvad.Vad] = None
        self.aggressiveness = config.webrtc_aggressiveness
        self.frame_duration_ms = config.webrtc_frame_duration_ms
        self._sample_rate = 16000  # WebRTC VAD expects 16kHz
        self._frame_buffer = bytearray()
        self._initialized = False
        
        # Calculate required frame size in bytes
        self._frame_size_samples = int(self._sample_rate * self.frame_duration_ms / 1000)
        self._frame_size_bytes = self._frame_size_samples * 2  # 16-bit = 2 bytes per sample
        
        logger.info(
            f"Initializing WebRTC VAD with aggressiveness={self.aggressiveness}, "
            f"frame_duration={self.frame_duration_ms}ms"
        )
    
    async def initialize(self) -> None:
        """Initialize WebRTC VAD.
        
        Creates and configures the WebRTC VAD instance.
        This is called automatically by the AudioStreamManager.
        """
        if self._initialized:
            return
            
        try:
            logger.info("Initializing WebRTC VAD...")
            
            # Create WebRTC VAD instance
            self.vad = webrtcvad.Vad()
            
            # Set aggressiveness level (0-3)
            # 0: Least aggressive, more likely to classify audio as speech
            # 3: Most aggressive, less likely to classify audio as speech
            self.vad.set_mode(self.aggressiveness)
            
            # Validate frame duration
            if self.frame_duration_ms not in [10, 20, 30]:
                logger.warning(
                    f"WebRTC VAD frame duration {self.frame_duration_ms}ms is not optimal. "
                    "Recommended: 10, 20, or 30ms"
                )
            
            self._initialized = True
            logger.info("WebRTC VAD initialization complete")
            
        except Exception as e:
            logger.error(f"Failed to initialize WebRTC VAD: {e}")
            raise RuntimeError(f"WebRTC VAD initialization failed: {e}") from e
    
    async def process_frame(self, audio_frame: np.ndarray) -> bool:
        """Process audio frame for speech detection.
        
        Args:
            audio_frame: Audio data as numpy array, shape (samples,) or (samples, channels)
            
        Returns:
            bool: True if speech is detected, False otherwise
            
        Raises:
            RuntimeError: If VAD is not initialized
        """
        if not self._initialized or self.vad is None:
            raise RuntimeError("WebRTC VAD not initialized. Call initialize() first.")
        
        try:
            # Convert numpy array to bytes
            audio_bytes = self._prepare_audio(audio_frame)
            
            # Add to frame buffer
            self._frame_buffer.extend(audio_bytes)
            
            # Process complete frames
            results = []
            while len(self._frame_buffer) >= self._frame_size_bytes:
                # Extract one frame
                frame_bytes = bytes(self._frame_buffer[:self._frame_size_bytes])
                self._frame_buffer = self._frame_buffer[self._frame_size_bytes:]
                
                # Process with WebRTC VAD
                is_speech = self.vad.is_speech(frame_bytes, self._sample_rate)
                results.append(is_speech)
                
                # Log detailed info in debug mode
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        f"WebRTC VAD: frame_size={len(frame_bytes)}, "
                        f"speech={is_speech}, aggressiveness={self.aggressiveness}"
                    )
            
            # Return True if any frame contained speech
            return any(results) if results else False
            
        except Exception as e:
            logger.error(f"WebRTC VAD processing error: {e}")
            # Don't raise - return False to continue processing
            return False
    
    def _prepare_audio(self, audio_frame: np.ndarray) -> bytes:
        """Prepare audio for WebRTC VAD processing.
        
        Args:
            audio_frame: Raw audio as numpy array
            
        Returns:
            bytes: Audio data as 16-bit PCM bytes
        """
        # Handle multi-channel audio (take first channel)
        if audio_frame.ndim > 1:
            audio_frame = audio_frame[:, 0]  # Take first channel
        
        # Resample from 48kHz to 16kHz if needed
        # Simple decimation (take every 3rd sample: 48000/16000 = 3)
        if len(audio_frame) > 0:
            # Assume input is 48kHz, downsample to 16kHz
            audio_frame = audio_frame[::3]  # Simple decimation
        
        # Normalize and convert to 16-bit integers
        if audio_frame.dtype != np.int16:
            # Assume input is float in [-1, 1] range
            if audio_frame.dtype == np.float32 or audio_frame.dtype == np.float64:
                # Convert float [-1, 1] to int16
                audio_frame = (audio_frame * 32767).astype(np.int16)
            else:
                # Convert other integer types
                audio_frame = audio_frame.astype(np.int16)
        
        # Convert to bytes
        return audio_frame.tobytes()
    
    async def cleanup(self) -> None:
        """Cleanup WebRTC VAD resources."""
        if self.vad is not None:
            # WebRTC VAD doesn't need explicit cleanup
            self.vad = None
        
        # Clear frame buffer
        self._frame_buffer.clear()
        
        self._initialized = False
        logger.info("WebRTC VAD cleanup complete")
    
    def get_model_info(self) -> dict:
        """Get information about the WebRTC VAD configuration.
        
        Returns:
            dict: VAD configuration and status
        """
        return {
            "status": "initialized" if self._initialized else "not_initialized",
            "model_type": "webrtc_vad",
            "aggressiveness": self.aggressiveness,
            "frame_duration_ms": self.frame_duration_ms,
            "sample_rate": self._sample_rate,
            "frame_size_bytes": self._frame_size_bytes,
            "frame_size_samples": self._frame_size_samples,
            "buffer_size": len(self._frame_buffer)
        }
    
    def update_aggressiveness(self, new_aggressiveness: int) -> None:
        """Update VAD aggressiveness dynamically.
        
        Args:
            new_aggressiveness: New aggressiveness level (0-3)
        """
        if not 0 <= new_aggressiveness <= 3:
            raise ValueError(f"Aggressiveness must be between 0 and 3, got {new_aggressiveness}")
        
        old_aggressiveness = self.aggressiveness
        self.aggressiveness = new_aggressiveness
        
        if self.vad is not None:
            self.vad.set_mode(new_aggressiveness)
        
        logger.info(
            f"Updated WebRTC VAD aggressiveness: {old_aggressiveness} -> {new_aggressiveness}"
        )
