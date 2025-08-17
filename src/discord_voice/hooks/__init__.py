"""Audio processing hooks."""

from .base import BaseHook
from .file_export import FileExportHook
from .transcription import TranscriptionHook
from .transcription_providers import (
    TranscriptionProvider,
    WhisperProvider,
    GoogleSpeechProvider,
    AzureSpeechProvider
)
from .agent import (
    AgentHook,
    AgentProtocol,
    WebhookAgentProtocol,
    WebSocketAgentProtocol
)

__all__ = [
    # Base hooks
    "BaseHook",
    "FileExportHook",
    "TranscriptionHook", 
    "AgentHook",
    
    # Transcription providers
    "TranscriptionProvider",
    "WhisperProvider",
    "GoogleSpeechProvider",
    "AzureSpeechProvider",
    
    # Agent protocols
    "AgentProtocol",
    "WebhookAgentProtocol",
    "WebSocketAgentProtocol"
]
