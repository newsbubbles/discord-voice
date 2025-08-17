"""Audio processing utilities."""

import logging
from typing import Optional

import numpy as np

from ..types import AudioFormat

logger = logging.getLogger(__name__)


class AudioProcessor:
    """Handles audio format conversions and processing."""
    
    def __init__(self, audio_format: AudioFormat):
        self.audio_format = audio_format
        
    def bytes_to_numpy(self, audio_bytes: bytes) -> np.ndarray:
        """Convert raw audio bytes to numpy array.
        
        Discord typically sends 16-bit PCM audio data.
        """
        try:
            # Convert bytes to 16-bit integers
            audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
            
            # Reshape for stereo if needed
            if self.audio_format.channels == 2 and len(audio_array) % 2 == 0:
                audio_array = audio_array.reshape(-1, 2)
                # Convert to mono by averaging channels for VAD processing
                audio_array = np.mean(audio_array, axis=1, dtype=np.int16)
            
            # Normalize to float32 [-1.0, 1.0] for VAD processing
            audio_float = audio_array.astype(np.float32) / 32768.0
            
            return audio_float
            
        except Exception as e:
            logger.error(f"Error converting audio bytes to numpy: {e}")
            # Return empty array on error
            return np.array([], dtype=np.float32)
            
    def numpy_to_bytes(self, audio_array: np.ndarray) -> bytes:
        """Convert numpy array back to raw audio bytes."""
        try:
            # Convert from float32 [-1.0, 1.0] back to int16
            audio_int16 = (audio_array * 32767).astype(np.int16)
            return audio_int16.tobytes()
            
        except Exception as e:
            logger.error(f"Error converting numpy to audio bytes: {e}")
            return b''
            
    def resample_audio(self, audio_array: np.ndarray, 
                      source_rate: int, target_rate: int) -> np.ndarray:
        """Resample audio array to target sample rate.
        
        Note: This is a simple implementation. For production use,
        consider using librosa or scipy for better quality resampling.
        """
        if source_rate == target_rate:
            return audio_array
            
        # Simple linear interpolation resampling
        ratio = target_rate / source_rate
        new_length = int(len(audio_array) * ratio)
        
        # Create new time indices
        old_indices = np.arange(len(audio_array))
        new_indices = np.linspace(0, len(audio_array) - 1, new_length)
        
        # Interpolate
        resampled = np.interp(new_indices, old_indices, audio_array)
        
        return resampled.astype(np.float32)
        
    def apply_gain(self, audio_array: np.ndarray, gain_db: float) -> np.ndarray:
        """Apply gain to audio array."""
        gain_linear = 10 ** (gain_db / 20.0)
        return np.clip(audio_array * gain_linear, -1.0, 1.0)
        
    def detect_silence(self, audio_array: np.ndarray, 
                      threshold: float = 0.01, min_duration_ms: int = 100) -> bool:
        """Detect if audio array contains mostly silence."""
        if len(audio_array) == 0:
            return True
            
        # Calculate RMS energy
        rms = np.sqrt(np.mean(audio_array ** 2))
        
        # Check if below threshold
        is_quiet = rms < threshold
        
        # For more sophisticated silence detection, you could also check
        # duration requirements here, but that would require tracking
        # state across multiple frames
        
        return is_quiet
        
    def get_audio_stats(self, audio_array: np.ndarray) -> dict:
        """Get statistics about an audio array."""
        if len(audio_array) == 0:
            return {
                'length': 0,
                'duration_ms': 0,
                'rms': 0.0,
                'peak': 0.0,
                'is_clipped': False
            }
            
        rms = np.sqrt(np.mean(audio_array ** 2))
        peak = np.max(np.abs(audio_array))
        duration_ms = len(audio_array) / self.audio_format.sample_rate * 1000
        is_clipped = peak >= 0.99  # Close to clipping
        
        return {
            'length': len(audio_array),
            'duration_ms': duration_ms,
            'rms': float(rms),
            'peak': float(peak),
            'is_clipped': is_clipped
        }
