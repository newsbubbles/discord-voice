"""WebRTC VAD implementation."""

import logging
from typing import Optional

import numpy as np
import webrtcvad

from .base import BaseVAD
from ..types import VADConfig


logger = logging.getLogger(__name__)


class WebRTCVAD(BaseVAD):
    """WebRTC Voice Activity Detection implementation.
    
    Uses the WebRTC VAD library for traditional signal processing-based
    voice activity detection. Fast and lightweight but less accurate than
    neural approaches.
    """
    
    def __init__(self, config: VADConfig):
        """Initialize WebRTC VAD.
        
        Args:
            config: VAD configuration
        """
        super().__init__(config.sensitivity)
        self.config = config
        self.vad: Optional[webrtcvad.Vad] = None
        self.sample_rate = 16000  # WebRTC VAD expects 8kHz, 16kHz, 32kHz, or 48kHz
        self.frame_duration_ms = config.webrtc_frame_duration_ms
        self.aggressiveness = config.webrtc_aggressiveness
        
        # Calculate frame size in samples
        self.frame_size = int(self.sample_rate * self.frame_duration_ms / 1000)
        
        # Internal state for smoothing
        self._audio_buffer = np.array([], dtype=np.int16)
        self._speech_frames = []
        self._speech_frame_window = 5  # Number of frames to consider
        self._speech_threshold = 0.6  # Fraction of frames that must be speech
        
    async def initialize(self) -> None:
        """Initialize the WebRTC VAD."""
        if self._is_initialized:
            return
            
        try:
            logger.info("Initializing WebRTC VAD...")
            
            # Create VAD instance
            self.vad = webrtcvad.Vad()
            
            # Set aggressiveness (0-3, higher = more aggressive)
            self.vad.set_mode(self.aggressiveness)
            
            # Validate frame duration
            if self.frame_duration_ms not in [10, 20, 30]:
                logger.warning(
                    f"WebRTC VAD frame duration {self.frame_duration_ms}ms not optimal. "
                    "Recommended: 10, 20, or 30ms"
                )
                
            self._is_initialized = True
            logger.info(
                f"WebRTC VAD initialized (mode={self.aggressiveness}, "
                f"frame_ms={self.frame_duration_ms})"
            )
            
        except Exception as e:
            logger.error(f"Failed to initialize WebRTC VAD: {e}")
            raise
            
    async def process_frame(self, audio_frame: np.ndarray) -> bool:
        """Process audio frame and return speech detection result.
        
        Args:
            audio_frame: Audio frame as numpy array (float32, normalized)
            
        Returns:
            True if speech is detected, False otherwise
        """
        self._ensure_initialized()
        
        try:
            # Convert float32 to int16 for WebRTC VAD
            audio_int16 = self._convert_to_int16(audio_frame)
            
            # Add to buffer
            self._audio_buffer = np.concatenate([self._audio_buffer, audio_int16])
            
            # Process complete frames
            speech_detected = False
            while len(self._audio_buffer) >= self.frame_size:
                frame = self._audio_buffer[:self.frame_size]
                self._audio_buffer = self._audio_buffer[self.frame_size:]
                
                # Check if frame contains speech
                frame_has_speech = self._is_speech_frame(frame)
                self._speech_frames.append(frame_has_speech)
                
                # Keep only recent frames
                if len(self._speech_frames) > self._speech_frame_window:
                    self._speech_frames = self._speech_frames[-self._speech_frame_window:]
                    
                # Determine overall speech detection based on recent frames
                if len(self._speech_frames) >= 3:  # Need at least 3 frames
                    speech_ratio = sum(self._speech_frames) / len(self._speech_frames)
                    if speech_ratio >= self._speech_threshold:
                        speech_detected = True
                        
            return speech_detected
            
        except Exception as e:
            logger.error(f"Error processing audio frame: {e}")
            return False
            
    def _convert_to_int16(self, audio_frame: np.ndarray) -> np.ndarray:
        """Convert float32 audio to int16 for WebRTC VAD.
        
        Args:
            audio_frame: Float32 audio frame (normalized to [-1.0, 1.0])
            
        Returns:
            Int16 audio frame
        """
        try:
            # Ensure we're working with float32
            audio_float = audio_frame.astype(np.float32)
            
            # Clamp to [-1.0, 1.0] to prevent overflow
            audio_float = np.clip(audio_float, -1.0, 1.0)
            
            # Convert to int16
            audio_int16 = (audio_float * 32767).astype(np.int16)
            
            return audio_int16
            
        except Exception as e:
            logger.error(f"Error converting audio to int16: {e}")
            # Return silence as fallback
            return np.zeros(len(audio_frame), dtype=np.int16)
            
    def _is_speech_frame(self, frame: np.ndarray) -> bool:
        """Check if a frame contains speech using WebRTC VAD.
        
        Args:
            frame: Audio frame (int16)
            
        Returns:
            True if frame contains speech
        """
        try:
            # Convert numpy array to bytes
            frame_bytes = frame.tobytes()
            
            # Use WebRTC VAD to detect speech
            is_speech = self.vad.is_speech(frame_bytes, self.sample_rate)
            
            return bool(is_speech)
            
        except Exception as e:
            logger.error(f"Error in WebRTC VAD speech detection: {e}")
            return False
            
    async def cleanup(self) -> None:
        """Cleanup resources."""
        try:
            self.vad = None
            self._audio_buffer = np.array([], dtype=np.int16)
            self._speech_frames.clear()
            
            logger.info("WebRTC VAD cleanup completed")
            
        except Exception as e:
            logger.error(f"Error during WebRTC VAD cleanup: {e}")
            
    def set_aggressiveness(self, mode: int) -> None:
        """Set VAD aggressiveness mode.
        
        Args:
            mode: Aggressiveness level (0-3)
                0: Quality mode - least aggressive
                1: Low bitrate mode
                2: Aggressive mode
                3: Very aggressive mode - most aggressive
        """
        if not (0 <= mode <= 3):
            raise ValueError("Aggressiveness mode must be between 0 and 3")
            
        self.aggressiveness = mode
        if self.vad:
            self.vad.set_mode(mode)
            logger.info(f"WebRTC VAD aggressiveness set to {mode}")
            
    def __str__(self) -> str:
        """String representation."""
        return f"WebRTCVAD(mode={self.aggressiveness}, frame_ms={self.frame_duration_ms})"
