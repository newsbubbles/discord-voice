"""Voice Activity Detection components."""

from .base import VADProcessor
from .silero import SileroVAD
from .webrtc import WebRTCVAD
from .factory import create_vad_processor

__all__ = ["VADProcessor", "SileroVAD", "WebRTCVAD", "create_vad_processor"]
