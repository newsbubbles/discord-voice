"""Silero VAD implementation."""

import asyncio
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio
from torch import nn

from .base import BaseVAD
from ..types import VADConfig


logger = logging.getLogger(__name__)


class SileroVAD(BaseVAD):
    """Silero Voice Activity Detection implementation.
    
    Uses the Silero VAD model for neural voice activity detection.
    More accurate than WebRTC VAD but requires more computational resources.
    """
    
    def __init__(self, config: VADConfig):
        """Initialize Silero VAD.
        
        Args:
            config: VAD configuration
        """
        super().__init__(config.sensitivity)
        self.config = config
        self.model: Optional[nn.Module] = None
        self.sample_rate = 16000  # Silero VAD expects 16kHz
        self.frame_size = int(self.sample_rate * config.frame_duration_ms / 1000)
        self.threshold = config.silero_threshold
        self.use_onnx = config.silero_use_onnx
        self.model_path = config.silero_model_path
        
        # Internal state
        self._audio_buffer = np.array([], dtype=np.float32)
        self._speech_probs = []
        self._speech_prob_window = 5  # Number of frames to average
        
    async def initialize(self) -> None:
        """Initialize the Silero VAD model."""
        if self._is_initialized:
            return
            
        try:
            logger.info("Initializing Silero VAD model...")
            
            if self.use_onnx:
                await self._load_onnx_model()
            else:
                await self._load_pytorch_model()
                
            self._is_initialized = True
            logger.info(f"Silero VAD initialized (threshold={self.threshold})")
            
        except Exception as e:
            logger.error(f"Failed to initialize Silero VAD: {e}")
            raise
            
    async def _load_pytorch_model(self) -> None:
        """Load the PyTorch Silero VAD model."""
        try:
            if self.model_path and Path(self.model_path).exists():
                # Load from custom path
                self.model = torch.jit.load(self.model_path)
                logger.info(f"Loaded Silero model from {self.model_path}")
            else:
                # Load from torch hub
                self.model, _ = torch.hub.load(
                    repo_or_dir='snakers4/silero-vad',
                    model='silero_vad',
                    force_reload=False,
                    onnx=False
                )
                logger.info("Loaded Silero model from torch hub")
                
            # Set to evaluation mode
            self.model.eval()
            
            # Move to CPU (we'll keep it simple for now)
            self.model = self.model.cpu()
            
        except Exception as e:
            logger.error(f"Failed to load PyTorch Silero model: {e}")
            raise
            
    async def _load_onnx_model(self) -> None:
        """Load the ONNX Silero VAD model."""
        try:
            import onnxruntime as ort
            
            if not self.model_path or not Path(self.model_path).exists():
                raise ValueError("ONNX model path must be specified and exist")
                
            self.model = ort.InferenceSession(self.model_path)
            logger.info(f"Loaded Silero ONNX model from {self.model_path}")
            
        except ImportError:
            raise ImportError("onnxruntime is required for ONNX model support")
        except Exception as e:
            logger.error(f"Failed to load ONNX Silero model: {e}")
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
            # Resample to 16kHz if needed
            if len(audio_frame) != self.frame_size:
                audio_frame = await self._resample_audio(audio_frame)
                
            # Add to buffer
            self._audio_buffer = np.concatenate([self._audio_buffer, audio_frame])
            
            # Process complete frames
            speech_detected = False
            while len(self._audio_buffer) >= self.frame_size:
                frame = self._audio_buffer[:self.frame_size]
                self._audio_buffer = self._audio_buffer[self.frame_size:]
                
                # Get speech probability
                speech_prob = await self._get_speech_probability(frame)
                self._speech_probs.append(speech_prob)
                
                # Keep only recent probabilities
                if len(self._speech_probs) > self._speech_prob_window:
                    self._speech_probs = self._speech_probs[-self._speech_prob_window:]
                    
                # Average recent probabilities for stability
                avg_prob = np.mean(self._speech_probs)
                
                if avg_prob > self.threshold:
                    speech_detected = True
                    
            return speech_detected
            
        except Exception as e:
            logger.error(f"Error processing audio frame: {e}")
            return False
            
    async def _resample_audio(self, audio_frame: np.ndarray) -> np.ndarray:
        """Resample audio to 16kHz for Silero VAD.
        
        Args:
            audio_frame: Input audio frame
            
        Returns:
            Resampled audio frame
        """
        try:
            # Convert to torch tensor
            audio_tensor = torch.from_numpy(audio_frame).float().unsqueeze(0)
            
            # Estimate original sample rate (this is a simplification)
            # In practice, you'd get this from the audio format
            original_sr = 48000  # Discord's sample rate
            
            # Resample to 16kHz
            resampler = torchaudio.transforms.Resample(
                orig_freq=original_sr,
                new_freq=self.sample_rate
            )
            
            resampled = resampler(audio_tensor)
            
            # Convert back to numpy and ensure correct frame size
            resampled_np = resampled.squeeze().numpy()
            
            # Pad or trim to exact frame size
            if len(resampled_np) < self.frame_size:
                # Pad with zeros
                padding = self.frame_size - len(resampled_np)
                resampled_np = np.pad(resampled_np, (0, padding), mode='constant')
            elif len(resampled_np) > self.frame_size:
                # Trim
                resampled_np = resampled_np[:self.frame_size]
                
            return resampled_np
            
        except Exception as e:
            logger.error(f"Error resampling audio: {e}")
            # Return zero-padded frame as fallback
            return np.zeros(self.frame_size, dtype=np.float32)
            
    async def _get_speech_probability(self, audio_frame: np.ndarray) -> float:
        """Get speech probability for an audio frame.
        
        Args:
            audio_frame: Audio frame (16kHz, float32)
            
        Returns:
            Speech probability (0.0 to 1.0)
        """
        try:
            if self.use_onnx:
                return await self._get_speech_probability_onnx(audio_frame)
            else:
                return await self._get_speech_probability_pytorch(audio_frame)
                
        except Exception as e:
            logger.error(f"Error getting speech probability: {e}")
            return 0.0
            
    async def _get_speech_probability_pytorch(self, audio_frame: np.ndarray) -> float:
        """Get speech probability using PyTorch model.
        
        Args:
            audio_frame: Audio frame
            
        Returns:
            Speech probability
        """
        try:
            # Convert to torch tensor
            audio_tensor = torch.from_numpy(audio_frame).float().unsqueeze(0)
            
            # Run inference
            with torch.no_grad():
                speech_prob = self.model(audio_tensor, self.sample_rate).item()
                
            return float(speech_prob)
            
        except Exception as e:
            logger.error(f"PyTorch inference error: {e}")
            return 0.0
            
    async def _get_speech_probability_onnx(self, audio_frame: np.ndarray) -> float:
        """Get speech probability using ONNX model.
        
        Args:
            audio_frame: Audio frame
            
        Returns:
            Speech probability
        """
        try:
            # Prepare input
            input_data = audio_frame.astype(np.float32).reshape(1, -1)
            
            # Run inference
            outputs = self.model.run(None, {'input': input_data})
            speech_prob = outputs[0][0]
            
            return float(speech_prob)
            
        except Exception as e:
            logger.error(f"ONNX inference error: {e}")
            return 0.0
            
    async def cleanup(self) -> None:
        """Cleanup resources."""
        try:
            if self.model is not None:
                if hasattr(self.model, 'close'):  # ONNX model
                    self.model.close()
                self.model = None
                
            self._audio_buffer = np.array([], dtype=np.float32)
            self._speech_probs.clear()
            
            logger.info("Silero VAD cleanup completed")
            
        except Exception as e:
            logger.error(f"Error during Silero VAD cleanup: {e}")
            
    def __str__(self) -> str:
        """String representation."""
        return f"SileroVAD(threshold={self.threshold}, onnx={self.use_onnx})"
