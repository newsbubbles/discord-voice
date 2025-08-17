"""Adaptive VAD implementation combining multiple approaches."""

import asyncio
import logging
from typing import Optional

import numpy as np

from .base import BaseVAD
from .silero import SileroVAD
from .webrtc import WebRTCVAD
from ..types import VADConfig


logger = logging.getLogger(__name__)


class AdaptiveVAD(BaseVAD):
    """Adaptive Voice Activity Detection implementation.
    
    Combines Silero VAD (primary) with WebRTC VAD (fallback) for
    robust speech detection. Falls back to WebRTC if Silero fails
    to initialize or encounters errors.
    """
    
    def __init__(self, config: VADConfig):
        """Initialize Adaptive VAD.
        
        Args:
            config: VAD configuration
        """
        super().__init__(config.sensitivity)
        self.config = config
        
        # VAD processors
        self.silero_vad: Optional[SileroVAD] = None
        self.webrtc_vad: Optional[WebRTCVAD] = None
        self.current_vad: Optional[BaseVAD] = None
        
        # State tracking
        self._silero_available = False
        self._webrtc_available = False
        self._fallback_active = False
        
        # Performance tracking
        self._silero_errors = 0
        self._max_silero_errors = 5  # Switch to WebRTC after this many errors
        
    async def initialize(self) -> None:
        """Initialize the adaptive VAD system."""
        if self._is_initialized:
            return
            
        logger.info("Initializing Adaptive VAD...")
        
        # Try to initialize Silero VAD first
        await self._initialize_silero()
        
        # Always initialize WebRTC as fallback
        await self._initialize_webrtc()
        
        # Select primary VAD
        if self._silero_available:
            self.current_vad = self.silero_vad
            logger.info("Adaptive VAD using Silero as primary")
        elif self._webrtc_available:
            self.current_vad = self.webrtc_vad
            self._fallback_active = True
            logger.info("Adaptive VAD using WebRTC (Silero unavailable)")
        else:
            raise RuntimeError("Failed to initialize any VAD processor")
            
        self._is_initialized = True
        logger.info("Adaptive VAD initialization complete")
        
    async def _initialize_silero(self) -> None:
        """Initialize Silero VAD."""
        try:
            self.silero_vad = SileroVAD(self.config)
            await self.silero_vad.initialize()
            self._silero_available = True
            logger.info("Silero VAD initialized successfully")
            
        except Exception as e:
            logger.warning(f"Failed to initialize Silero VAD: {e}")
            self.silero_vad = None
            self._silero_available = False
            
    async def _initialize_webrtc(self) -> None:
        """Initialize WebRTC VAD."""
        try:
            self.webrtc_vad = WebRTCVAD(self.config)
            await self.webrtc_vad.initialize()
            self._webrtc_available = True
            logger.info("WebRTC VAD initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize WebRTC VAD: {e}")
            self.webrtc_vad = None
            self._webrtc_available = False
            
    async def process_frame(self, audio_frame: np.ndarray) -> bool:
        """Process audio frame with adaptive VAD selection.
        
        Args:
            audio_frame: Audio frame as numpy array (float32, normalized)
            
        Returns:
            True if speech is detected, False otherwise
        """
        self._ensure_initialized()
        
        if not self.current_vad:
            logger.error("No VAD processor available")
            return False
            
        try:
            # Process with current VAD
            result = await self.current_vad.process_frame(audio_frame)
            
            # Reset error count on success
            if self.current_vad == self.silero_vad:
                self._silero_errors = 0
                
            return result
            
        except Exception as e:
            logger.error(f"Error in {type(self.current_vad).__name__}: {e}")
            
            # Handle Silero errors
            if self.current_vad == self.silero_vad:
                self._silero_errors += 1
                
                # Switch to WebRTC if too many Silero errors
                if (self._silero_errors >= self._max_silero_errors and 
                    self._webrtc_available and not self._fallback_active):
                    
                    logger.warning(
                        f"Switching to WebRTC VAD after {self._silero_errors} Silero errors"
                    )
                    await self._switch_to_webrtc()
                    
                    # Try processing with WebRTC
                    try:
                        return await self.current_vad.process_frame(audio_frame)
                    except Exception as e2:
                        logger.error(f"WebRTC VAD also failed: {e2}")
                        return False
                        
            return False
            
    async def _switch_to_webrtc(self) -> None:
        """Switch to WebRTC VAD as fallback."""
        if self._webrtc_available:
            self.current_vad = self.webrtc_vad
            self._fallback_active = True
            logger.info("Switched to WebRTC VAD fallback")
        else:
            logger.error("Cannot switch to WebRTC VAD - not available")
            
    async def switch_to_silero(self) -> bool:
        """Manually switch back to Silero VAD.
        
        Returns:
            True if switch was successful, False otherwise
        """
        if not self._silero_available:
            logger.warning("Cannot switch to Silero VAD - not available")
            return False
            
        try:
            # Test Silero with a dummy frame
            dummy_frame = np.zeros(1024, dtype=np.float32)
            await self.silero_vad.process_frame(dummy_frame)
            
            # Switch if test successful
            self.current_vad = self.silero_vad
            self._fallback_active = False
            self._silero_errors = 0
            
            logger.info("Successfully switched back to Silero VAD")
            return True
            
        except Exception as e:
            logger.error(f"Failed to switch back to Silero VAD: {e}")
            return False
            
    async def cleanup(self) -> None:
        """Cleanup all VAD resources."""
        try:
            if self.silero_vad:
                await self.silero_vad.cleanup()
                
            if self.webrtc_vad:
                await self.webrtc_vad.cleanup()
                
            self.current_vad = None
            self.silero_vad = None
            self.webrtc_vad = None
            
            logger.info("Adaptive VAD cleanup completed")
            
        except Exception as e:
            logger.error(f"Error during Adaptive VAD cleanup: {e}")
            
    @property
    def is_using_silero(self) -> bool:
        """Check if currently using Silero VAD."""
        return self.current_vad == self.silero_vad
        
    @property
    def is_using_webrtc(self) -> bool:
        """Check if currently using WebRTC VAD."""
        return self.current_vad == self.webrtc_vad
        
    @property
    def is_fallback_active(self) -> bool:
        """Check if fallback mode is active."""
        return self._fallback_active
        
    @property
    def silero_error_count(self) -> int:
        """Get current Silero error count."""
        return self._silero_errors
        
    def get_status(self) -> dict:
        """Get detailed status information.
        
        Returns:
            Dictionary with status information
        """
        return {
            "current_vad": type(self.current_vad).__name__ if self.current_vad else None,
            "silero_available": self._silero_available,
            "webrtc_available": self._webrtc_available,
            "fallback_active": self._fallback_active,
            "silero_errors": self._silero_errors,
            "max_errors_threshold": self._max_silero_errors
        }
        
    def __str__(self) -> str:
        """String representation."""
        current = type(self.current_vad).__name__ if self.current_vad else "None"
        return f"AdaptiveVAD(current={current}, fallback={self._fallback_active})"
