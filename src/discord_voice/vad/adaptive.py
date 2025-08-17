"""Adaptive VAD that switches between implementations for optimal performance."""

import asyncio
import logging
from typing import Optional

import numpy as np

from ..types import VADConfig, VADProcessor
from .base import BaseVAD
from .silero import SileroVAD
from .webrtc import WebRTCVAD

logger = logging.getLogger(__name__)


class AdaptiveVAD(BaseVAD):
    """Adaptive VAD that intelligently switches between implementations.
    
    This VAD implementation provides the best of both worlds:
    - Primary: Silero VAD for high accuracy
    - Fallback: WebRTC VAD for reliability
    
    Features:
    - Automatic fallback on errors
    - Performance monitoring
    - Dynamic switching based on conditions
    - Seamless error recovery
    """
    
    def __init__(self, config: VADConfig):
        super().__init__(config)
        self.config = config
        
        # Initialize both VAD implementations
        self.primary_vad = SileroVAD(config)
        self.fallback_vad = WebRTCVAD(config)
        
        # State management
        self.use_fallback = False
        self.primary_error_count = 0
        self.max_errors_before_fallback = 5
        self.last_error: Optional[Exception] = None
        
        # Performance tracking
        self.primary_success_count = 0
        self.fallback_usage_count = 0
        
        logger.info("Initializing Adaptive VAD with Silero primary and WebRTC fallback")
    
    async def initialize(self) -> None:
        """Initialize both VAD implementations."""
        logger.info("Initializing Adaptive VAD components...")
        
        # Try to initialize primary VAD (Silero)
        try:
            await self.primary_vad.initialize()
            logger.info("Primary VAD (Silero) initialized successfully")
        except Exception as e:
            logger.warning(f"Primary VAD (Silero) initialization failed: {e}")
            self.use_fallback = True
            self.last_error = e
        
        # Always initialize fallback VAD (WebRTC)
        try:
            await self.fallback_vad.initialize()
            logger.info("Fallback VAD (WebRTC) initialized successfully")
        except Exception as e:
            logger.error(f"Fallback VAD (WebRTC) initialization failed: {e}")
            if self.use_fallback:
                # Both failed - this is a critical error
                raise RuntimeError("Both primary and fallback VAD initialization failed") from e
        
        if self.use_fallback:
            logger.warning("Starting with fallback VAD due to primary initialization failure")
        else:
            logger.info("Adaptive VAD initialization complete - using primary VAD")
    
    async def process_frame(self, audio_frame: np.ndarray) -> bool:
        """Process audio frame using adaptive VAD selection.
        
        Args:
            audio_frame: Audio data as numpy array
            
        Returns:
            bool: True if speech is detected, False otherwise
        """
        # Try primary VAD first (unless we're in fallback mode)
        if not self.use_fallback:
            try:
                result = await self.primary_vad.process_frame(audio_frame)
                self.primary_success_count += 1
                
                # Reset error count on success
                if self.primary_error_count > 0:
                    logger.info("Primary VAD recovered, resetting error count")
                    self.primary_error_count = 0
                
                return result
                
            except Exception as e:
                self.primary_error_count += 1
                self.last_error = e
                
                logger.warning(
                    f"Primary VAD error ({self.primary_error_count}/{self.max_errors_before_fallback}): {e}"
                )
                
                # Switch to fallback if too many errors
                if self.primary_error_count >= self.max_errors_before_fallback:
                    logger.error(
                        f"Primary VAD failed {self.max_errors_before_fallback} times, "
                        "switching to fallback mode"
                    )
                    self.use_fallback = True
        
        # Use fallback VAD
        try:
            result = await self.fallback_vad.process_frame(audio_frame)
            self.fallback_usage_count += 1
            return result
            
        except Exception as e:
            logger.error(f"Fallback VAD also failed: {e}")
            # If both fail, return False (no speech detected)
            return False
    
    async def cleanup(self) -> None:
        """Cleanup both VAD implementations."""
        logger.info("Cleaning up Adaptive VAD...")
        
        # Cleanup primary VAD
        try:
            await self.primary_vad.cleanup()
        except Exception as e:
            logger.warning(f"Error cleaning up primary VAD: {e}")
        
        # Cleanup fallback VAD
        try:
            await self.fallback_vad.cleanup()
        except Exception as e:
            logger.warning(f"Error cleaning up fallback VAD: {e}")
        
        logger.info("Adaptive VAD cleanup complete")
    
    def get_status(self) -> dict:
        """Get detailed status of the adaptive VAD system.
        
        Returns:
            dict: Comprehensive status information
        """
        return {
            "current_vad": "fallback" if self.use_fallback else "primary",
            "primary_vad": self.primary_vad.get_model_info(),
            "fallback_vad": self.fallback_vad.get_model_info(),
            "performance": {
                "primary_success_count": self.primary_success_count,
                "fallback_usage_count": self.fallback_usage_count,
                "primary_error_count": self.primary_error_count,
                "max_errors_before_fallback": self.max_errors_before_fallback
            },
            "last_error": str(self.last_error) if self.last_error else None,
            "health": self._assess_health()
        }
    
    def _assess_health(self) -> str:
        """Assess the overall health of the VAD system.
        
        Returns:
            str: Health status ("healthy", "degraded", "critical")
        """
        if not self.use_fallback and self.primary_error_count == 0:
            return "healthy"
        elif self.use_fallback and self.fallback_vad.get_model_info().get("status") == "initialized":
            return "degraded"
        else:
            return "critical"
    
    async def force_primary_retry(self) -> bool:
        """Force a retry of the primary VAD initialization.
        
        Returns:
            bool: True if primary VAD was successfully reinitialized
        """
        if not self.use_fallback:
            logger.info("Primary VAD is already active")
            return True
        
        logger.info("Attempting to reinitialize primary VAD...")
        
        try:
            # Cleanup and reinitialize primary VAD
            await self.primary_vad.cleanup()
            await self.primary_vad.initialize()
            
            # Reset state
            self.use_fallback = False
            self.primary_error_count = 0
            self.last_error = None
            
            logger.info("Primary VAD successfully reinitialized")
            return True
            
        except Exception as e:
            logger.error(f"Primary VAD reinitializtion failed: {e}")
            self.last_error = e
            return False
    
    def update_fallback_threshold(self, max_errors: int) -> None:
        """Update the error threshold for switching to fallback.
        
        Args:
            max_errors: Maximum errors before switching to fallback
        """
        if max_errors < 1:
            raise ValueError("Max errors must be at least 1")
        
        old_threshold = self.max_errors_before_fallback
        self.max_errors_before_fallback = max_errors
        
        logger.info(
            f"Updated fallback threshold: {old_threshold} -> {max_errors}"
        )
    
    async def test_both_vads(self, test_audio: np.ndarray) -> dict:
        """Test both VAD implementations with the same audio.
        
        Args:
            test_audio: Audio data for testing
            
        Returns:
            dict: Test results from both VADs
        """
        results = {
            "primary": {"status": "not_tested", "result": None, "error": None},
            "fallback": {"status": "not_tested", "result": None, "error": None}
        }
        
        # Test primary VAD
        try:
            primary_result = await self.primary_vad.process_frame(test_audio)
            results["primary"] = {
                "status": "success",
                "result": primary_result,
                "error": None
            }
        except Exception as e:
            results["primary"] = {
                "status": "error",
                "result": None,
                "error": str(e)
            }
        
        # Test fallback VAD
        try:
            fallback_result = await self.fallback_vad.process_frame(test_audio)
            results["fallback"] = {
                "status": "success",
                "result": fallback_result,
                "error": None
            }
        except Exception as e:
            results["fallback"] = {
                "status": "error",
                "result": None,
                "error": str(e)
            }
        
        return results
