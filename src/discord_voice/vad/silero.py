"""Silero VAD implementation for high-accuracy speech detection."""

import asyncio
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio
from torch import Tensor

from ..types import VADConfig, VADProcessor
from .base import BaseVAD

logger = logging.getLogger(__name__)


class SileroVAD(BaseVAD):
    """High-accuracy neural VAD using Silero models.
    
    Silero VAD provides state-of-the-art voice activity detection using
    optimized neural networks. It's designed for real-time processing
    with <1ms latency per 30ms audio chunk.
    
    Features:
    - High accuracy speech detection
    - CPU-optimized inference
    - No GPU dependency
    - Handles various audio conditions
    - Production-ready performance
    """
    
    def __init__(self, config: VADConfig):
        super().__init__(config)
        self.model: Optional[torch.jit.ScriptModule] = None
        self.threshold = config.silero_threshold
        self.model_path = config.silero_model_path
        self.use_onnx = config.silero_use_onnx
        self._sample_rate = 16000  # Silero VAD expects 16kHz
        self._initialized = False
        
        # Audio preprocessing
        self._resampler: Optional[torchaudio.transforms.Resample] = None
        
        logger.info(f"Initializing Silero VAD with threshold={self.threshold}")
    
    async def initialize(self) -> None:
        """Initialize Silero VAD model.
        
        Downloads the model if not present and loads it for inference.
        This is called automatically by the AudioStreamManager.
        """
        if self._initialized:
            return
            
        try:
            logger.info("Loading Silero VAD model...")
            
            # Load model from local path or download from hub
            if self.model_path and Path(self.model_path).exists():
                self.model = torch.jit.load(self.model_path)
                logger.info(f"Loaded Silero model from {self.model_path}")
            else:
                # Download from Silero hub
                self.model, utils = torch.hub.load(
                    repo_or_dir='silero-ai/silero-vad',
                    model='silero_vad',
                    force_reload=False,
                    onnx=self.use_onnx
                )
                logger.info("Downloaded and loaded Silero VAD model from hub")
            
            # Set model to evaluation mode
            self.model.eval()
            
            # Initialize resampler if needed (Discord uses 48kHz, Silero needs 16kHz)
            self._resampler = torchaudio.transforms.Resample(
                orig_freq=48000,
                new_freq=self._sample_rate
            )
            
            self._initialized = True
            logger.info("Silero VAD initialization complete")
            
        except Exception as e:
            logger.error(f"Failed to initialize Silero VAD: {e}")
            raise RuntimeError(f"Silero VAD initialization failed: {e}") from e
    
    async def process_frame(self, audio_frame: np.ndarray) -> bool:
        """Process audio frame for speech detection.
        
        Args:
            audio_frame: Audio data as numpy array, shape (samples,) or (samples, channels)
            
        Returns:
            bool: True if speech is detected, False otherwise
            
        Raises:
            RuntimeError: If VAD is not initialized
        """
        if not self._initialized or self.model is None:
            raise RuntimeError("Silero VAD not initialized. Call initialize() first.")
        
        try:
            # Ensure we have the right shape and type
            audio_tensor = self._prepare_audio(audio_frame)
            
            # Run VAD inference
            with torch.no_grad():
                speech_prob = self.model(audio_tensor, self._sample_rate).item()
            
            # Apply threshold
            is_speech = speech_prob > self.threshold
            
            # Log detailed info in debug mode
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"Silero VAD: prob={speech_prob:.3f}, threshold={self.threshold:.3f}, "
                    f"speech={is_speech}, shape={audio_tensor.shape}"
                )
            
            return is_speech
            
        except Exception as e:
            logger.error(f"Silero VAD processing error: {e}")
            # Don't raise - return False to continue processing
            return False
    
    def _prepare_audio(self, audio_frame: np.ndarray) -> Tensor:
        """Prepare audio for Silero VAD processing.
        
        Args:
            audio_frame: Raw audio as numpy array
            
        Returns:
            torch.Tensor: Preprocessed audio tensor
        """
        # Convert to torch tensor
        audio_tensor = torch.from_numpy(audio_frame).float()
        
        # Handle multi-channel audio (take first channel)
        if audio_tensor.dim() > 1:
            audio_tensor = audio_tensor[:, 0]  # Take first channel
        
        # Ensure 1D tensor
        if audio_tensor.dim() == 0:
            audio_tensor = audio_tensor.unsqueeze(0)
        
        # Resample if needed (Discord 48kHz -> Silero 16kHz)
        if self._resampler is not None:
            audio_tensor = self._resampler(audio_tensor.unsqueeze(0)).squeeze(0)
        
        # Normalize audio to [-1, 1] range if needed
        if audio_tensor.abs().max() > 1.0:
            audio_tensor = audio_tensor / audio_tensor.abs().max()
        
        return audio_tensor
    
    async def cleanup(self) -> None:
        """Cleanup Silero VAD resources."""
        if self.model is not None:
            # Clear model from memory
            del self.model
            self.model = None
        
        if self._resampler is not None:
            del self._resampler
            self._resampler = None
        
        # Clear torch cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._initialized = False
        logger.info("Silero VAD cleanup complete")
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model.
        
        Returns:
            dict: Model information including version, parameters, etc.
        """
        if not self._initialized or self.model is None:
            return {"status": "not_initialized"}
        
        try:
            # Get model parameters count
            total_params = sum(p.numel() for p in self.model.parameters())
            
            return {
                "status": "initialized",
                "model_type": "silero_vad",
                "threshold": self.threshold,
                "sample_rate": self._sample_rate,
                "use_onnx": self.use_onnx,
                "total_parameters": total_params,
                "model_path": self.model_path or "hub_download"
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    def update_threshold(self, new_threshold: float) -> None:
        """Update VAD threshold dynamically.
        
        Args:
            new_threshold: New threshold value (0.0 - 1.0)
        """
        if not 0.0 <= new_threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0.0 and 1.0, got {new_threshold}")
        
        old_threshold = self.threshold
        self.threshold = new_threshold
        logger.info(f"Updated Silero VAD threshold: {old_threshold:.3f} -> {new_threshold:.3f}")
