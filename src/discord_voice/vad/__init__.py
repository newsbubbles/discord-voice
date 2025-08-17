"""Voice Activity Detection implementations."""

from .adaptive import AdaptiveVAD
from .base import BaseVAD
from .silero import SileroVAD
from .webrtc import WebRTCVAD

__all__ = [
    "BaseVAD",
    "SileroVAD", 
    "WebRTCVAD",
    "AdaptiveVAD"
]


def create_vad_processor(config):
    """Factory function to create VAD processor based on configuration.
    
    Args:
        config: VADConfig instance
        
    Returns:
        VADProcessor: Configured VAD implementation
        
    Raises:
        ValueError: If VAD type is not supported
    """
    vad_type = config.vad_type.lower()
    
    if vad_type == "silero":
        return SileroVAD(config)
    elif vad_type == "webrtc":
        return WebRTCVAD(config)
    elif vad_type == "adaptive":
        return AdaptiveVAD(config)
    else:
        raise ValueError(
            f"Unsupported VAD type: {vad_type}. "
            "Supported types: 'silero', 'webrtc', 'adaptive'"
        )
