"""Base VAD processor interface."""

from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np


class VADProcessor(Protocol):
    """Voice Activity Detection processor protocol."""
    
    async def process_frame(self, audio_frame: np.ndarray) -> bool:
        """Process audio frame and return whether speech is detected.
        
        Args:
            audio_frame: Audio frame as numpy array (float32, normalized to [-1.0, 1.0])
            
        Returns:
            True if speech is detected, False otherwise
        """
        ...
    
    async def cleanup(self) -> None:
        """Cleanup resources."""
        ...


class BaseVAD(ABC):
    """Base class for VAD implementations."""
    
    def __init__(self, sensitivity: float = 0.5):
        self.sensitivity = sensitivity
        self._is_initialized = False
        
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the VAD processor."""
        pass
        
    @abstractmethod
    async def process_frame(self, audio_frame: np.ndarray) -> bool:
        """Process audio frame and return whether speech is detected."""
        pass
        
    async def cleanup(self) -> None:
        """Cleanup resources. Override if needed."""
        pass
        
    def _ensure_initialized(self) -> None:
        """Ensure the VAD is initialized."""
        if not self._is_initialized:
            raise RuntimeError("VAD processor not initialized. Call initialize() first.")
