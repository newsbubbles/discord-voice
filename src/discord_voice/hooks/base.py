"""Base hook implementation."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from ..types import AudioChunk


class BaseHook(ABC):
    """Base class for audio processing hooks.
    
    Hooks provide a way to process audio chunks and voice events
    without modifying the core client logic.
    """
    
    def __init__(self, name: Optional[str] = None):
        """Initialize the hook.
        
        Args:
            name: Optional name for the hook (defaults to class name)
        """
        self.name = name or self.__class__.__name__
        self._is_enabled = True
        
    @abstractmethod
    async def on_chunk_ready(self, chunk: AudioChunk) -> None:
        """Called when an audio chunk is ready for processing.
        
        Args:
            chunk: Audio chunk with metadata
        """
        pass
    
    @abstractmethod
    async def on_speaking_start(self, user_id: int, user_name: str) -> None:
        """Called when a user starts speaking.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        pass
    
    @abstractmethod
    async def on_speaking_stop(self, user_id: int, user_name: str) -> None:
        """Called when a user stops speaking.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        pass
    
    async def on_user_join(self, user_id: int, user_name: str) -> None:
        """Called when a user joins the voice channel.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        pass
        
    async def on_user_leave(self, user_id: int, user_name: str) -> None:
        """Called when a user leaves the voice channel.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        pass
    
    async def cleanup(self) -> None:
        """Cleanup hook resources. Override if needed."""
        pass
        
    def enable(self) -> None:
        """Enable the hook."""
        self._is_enabled = True
        
    def disable(self) -> None:
        """Disable the hook."""
        self._is_enabled = False
        
    @property
    def is_enabled(self) -> bool:
        """Check if the hook is enabled."""
        return self._is_enabled
        
    def __str__(self) -> str:
        """String representation of the hook."""
        return f"{self.name}(enabled={self._is_enabled})"
