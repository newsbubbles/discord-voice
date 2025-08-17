"""Agent hook implementation for real-time agent integration."""

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union, Callable

from .base import BaseHook
from ..types import AudioChunk


logger = logging.getLogger(__name__)


class AgentProtocol(ABC):
    """Abstract base class for agent communication protocols."""
    
    @abstractmethod
    async def send_transcript(self, user_id: int, user_name: str, text: str, 
                             metadata: Optional[Dict[str, Any]] = None) -> None:
        """Send transcription to agent.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
            text: Transcribed text
            metadata: Optional metadata
        """
        pass
        
    @abstractmethod
    async def send_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Send event to agent.
        
        Args:
            event_type: Event type (e.g., 'user_join', 'user_leave')
            data: Event data
        """
        pass
        
    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup agent resources."""
        pass


class WebhookAgentProtocol(AgentProtocol):
    """Webhook-based agent protocol implementation."""
    
    def __init__(self, 
                 webhook_url: str,
                 auth_token: Optional[str] = None,
                 custom_headers: Optional[Dict[str, str]] = None,
                 timeout: float = 5.0,
                 retry_count: int = 3):
        """Initialize webhook agent protocol.
        
        Args:
            webhook_url: Webhook URL
            auth_token: Optional authentication token
            custom_headers: Optional custom HTTP headers
            timeout: Request timeout in seconds
            retry_count: Number of retry attempts
        """
        self.webhook_url = webhook_url
        self.auth_token = auth_token
        self.custom_headers = custom_headers or {}
        self.timeout = timeout
        self.retry_count = retry_count
        
    async def initialize(self) -> None:
        """Initialize the webhook agent protocol."""
        try:
            import aiohttp
            
            # Set up headers
            self.headers = {
                "Content-Type": "application/json",
                **self.custom_headers
            }
            
            if self.auth_token:
                self.headers["Authorization"] = f"Bearer {self.auth_token}"
                
            # Create session
            self.session = aiohttp.ClientSession(headers=self.headers)
            logger.info(f"Webhook agent protocol initialized for {self.webhook_url}")
            
        except ImportError:
            raise ImportError("aiohttp package is required for WebhookAgentProtocol")
        except Exception as e:
            logger.error(f"Failed to initialize webhook agent protocol: {e}")
            raise
            
    async def send_transcript(self, user_id: int, user_name: str, text: str, 
                             metadata: Optional[Dict[str, Any]] = None) -> None:
        """Send transcription to agent via webhook.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
            text: Transcribed text
            metadata: Optional metadata
        """
        if not hasattr(self, 'session'):
            raise RuntimeError("Webhook agent protocol not initialized")
            
        payload = {
            "type": "transcript",
            "user_id": user_id,
            "user_name": user_name,
            "text": text,
            "timestamp": asyncio.get_event_loop().time(),
            "metadata": metadata or {}
        }
        
        await self._send_request(payload)
        
    async def send_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Send event to agent via webhook.
        
        Args:
            event_type: Event type
            data: Event data
        """
        if not hasattr(self, 'session'):
            raise RuntimeError("Webhook agent protocol not initialized")
            
        payload = {
            "type": "event",
            "event_type": event_type,
            "timestamp": asyncio.get_event_loop().time(),
            "data": data
        }
        
        await self._send_request(payload)
        
    async def _send_request(self, payload: Dict[str, Any]) -> None:
        """Send request to webhook with retry logic.
        
        Args:
            payload: Request payload
        """
        for attempt in range(self.retry_count + 1):
            try:
                async with self.session.post(
                    self.webhook_url,
                    json=payload,
                    timeout=self.timeout
                ) as response:
                    if response.status >= 200 and response.status < 300:
                        logger.debug(f"Webhook request successful: {response.status}")
                        return
                    else:
                        logger.warning(
                            f"Webhook request failed (attempt {attempt+1}/{self.retry_count+1}): "
                            f"{response.status} {response.reason}"
                        )
                        
            except asyncio.TimeoutError:
                logger.warning(
                    f"Webhook request timed out (attempt {attempt+1}/{self.retry_count+1})"
                )
            except Exception as e:
                logger.error(
                    f"Webhook request error (attempt {attempt+1}/{self.retry_count+1}): {e}"
                )
                
            # Don't sleep on the last attempt
            if attempt < self.retry_count:
                await asyncio.sleep(min(2 ** attempt, 30))  # Exponential backoff
                
    async def cleanup(self) -> None:
        """Cleanup webhook agent resources."""
        if hasattr(self, 'session'):
            await self.session.close()
        logger.info("Webhook agent protocol cleanup completed")


class WebSocketAgentProtocol(AgentProtocol):
    """WebSocket-based agent protocol implementation."""
    
    def __init__(self, 
                 websocket_url: str,
                 auth_token: Optional[str] = None,
                 reconnect_interval: float = 5.0,
                 max_reconnect_attempts: int = 10):
        """Initialize WebSocket agent protocol.
        
        Args:
            websocket_url: WebSocket URL
            auth_token: Optional authentication token
            reconnect_interval: Reconnection interval in seconds
            max_reconnect_attempts: Maximum reconnection attempts
        """
        self.websocket_url = websocket_url
        self.auth_token = auth_token
        self.reconnect_interval = reconnect_interval
        self.max_reconnect_attempts = max_reconnect_attempts
        
        # Internal state
        self._ws = None
        self._connect_task: Optional[asyncio.Task] = None
        self._is_running = False
        self._reconnect_count = 0
        self._message_queue = asyncio.Queue()
        
    async def initialize(self) -> None:
        """Initialize the WebSocket agent protocol."""
        try:
            import websockets
            
            self._is_running = True
            self._connect_task = asyncio.create_task(self._connection_manager())
            logger.info(f"WebSocket agent protocol initialized for {self.websocket_url}")
            
        except ImportError:
            raise ImportError("websockets package is required for WebSocketAgentProtocol")
        except Exception as e:
            logger.error(f"Failed to initialize WebSocket agent protocol: {e}")
            raise
            
    async def _connection_manager(self) -> None:
        """Manage WebSocket connection with reconnection logic."""
        import websockets
        from websockets.exceptions import WebSocketException
        
        self._reconnect_count = 0
        
        while self._is_running:
            try:
                # Connect with auth token if provided
                headers = {}
                if self.auth_token:
                    headers["Authorization"] = f"Bearer {self.auth_token}"
                    
                async with websockets.connect(self.websocket_url, extra_headers=headers) as websocket:
                    self._ws = websocket
                    self._reconnect_count = 0
                    logger.info(f"Connected to WebSocket at {self.websocket_url}")
                    
                    # Start message sender
                    sender_task = asyncio.create_task(self._message_sender())
                    
                    # Keep connection alive
                    while self._is_running:
                        try:
                            message = await websocket.recv()
                            logger.debug(f"Received WebSocket message: {message}")
                            
                        except WebSocketException as e:
                            logger.warning(f"WebSocket error: {e}")
                            break
                            
                    # Cancel sender task
                    sender_task.cancel()
                    try:
                        await sender_task
                    except asyncio.CancelledError:
                        pass
                        
            except WebSocketException as e:
                self._ws = None
                self._reconnect_count += 1
                
                if self._reconnect_count > self.max_reconnect_attempts:
                    logger.error(f"Maximum reconnection attempts reached: {self.max_reconnect_attempts}")
                    break
                    
                retry_delay = min(self.reconnect_interval * (2 ** (self._reconnect_count - 1)), 60)
                logger.warning(
                    f"WebSocket connection failed (attempt {self._reconnect_count}/{self.max_reconnect_attempts}). "
                    f"Retrying in {retry_delay:.1f}s: {e}"
                )
                
                await asyncio.sleep(retry_delay)
                
        self._ws = None
        logger.info("WebSocket connection manager stopped")
        
    async def _message_sender(self) -> None:
        """Send queued messages to WebSocket."""
        while self._is_running and self._ws is not None:
            try:
                # Get message from queue with timeout
                message = await asyncio.wait_for(
                    self._message_queue.get(),
                    timeout=1.0
                )
                
                # Send message
                await self._ws.send(json.dumps(message))
                logger.debug(f"Sent WebSocket message: {message['type']}")
                
            except asyncio.TimeoutError:
                # Timeout is normal, just continue
                continue
            except Exception as e:
                logger.error(f"Error sending WebSocket message: {e}")
                
    async def send_transcript(self, user_id: int, user_name: str, text: str, 
                              metadata: Optional[Dict[str, Any]] = None) -> None:
        """Send transcription to agent via WebSocket.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
            text: Transcribed text
            metadata: Optional metadata
        """
        payload = {
            "type": "transcript",
            "user_id": user_id,
            "user_name": user_name,
            "text": text,
            "timestamp": asyncio.get_event_loop().time(),
            "metadata": metadata or {}
        }
        
        await self._message_queue.put(payload)
        
    async def send_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Send event to agent via WebSocket.
        
        Args:
            event_type: Event type
            data: Event data
        """
        payload = {
            "type": "event",
            "event_type": event_type,
            "timestamp": asyncio.get_event_loop().time(),
            "data": data
        }
        
        await self._message_queue.put(payload)
        
    async def cleanup(self) -> None:
        """Cleanup WebSocket agent resources."""
        self._is_running = False
        
        if self._connect_task and not self._connect_task.done():
            self._connect_task.cancel()
            try:
                await self._connect_task
            except asyncio.CancelledError:
                pass
                
        logger.info("WebSocket agent protocol cleanup completed")


class AgentHook(BaseHook):
    """Hook for real-time agent integration.
    
    Forwards transcriptions and events to an agent via the specified protocol.
    Supports multiple communication protocols (WebSocket, HTTP webhooks).
    """
    
    def __init__(self, 
                 protocol: AgentProtocol,
                 name: str = "AgentHook",
                 forward_transcripts: bool = True,
                 forward_events: bool = True,
                 metadata_callback: Optional[Callable[[AudioChunk], Dict[str, Any]]] = None):
        """Initialize the agent hook.
        
        Args:
            protocol: Agent communication protocol
            name: Hook name
            forward_transcripts: Whether to forward transcriptions
            forward_events: Whether to forward events
            metadata_callback: Optional callback for generating metadata
        """
        super().__init__(name)
        
        self.protocol = protocol
        self.forward_transcripts = forward_transcripts
        self.forward_events = forward_events
        self.metadata_callback = metadata_callback
        
        # Statistics
        self._transcripts_sent = 0
        self._events_sent = 0
        self._errors = 0
        
    async def initialize(self) -> None:
        """Initialize the agent hook."""
        try:
            # Initialize protocol if it has an initialize method
            if hasattr(self.protocol, 'initialize'):
                await self.protocol.initialize()
                
            logger.info(f"AgentHook initialized with {type(self.protocol).__name__}")
            
        except Exception as e:
            logger.error(f"Failed to initialize AgentHook: {e}")
            raise
            
    async def on_chunk_ready(self, chunk: AudioChunk) -> None:
        """Handle audio chunk ready event.
        
        This hook doesn't directly process audio chunks, only
        transcribed text via transcription callbacks.
        
        Args:
            chunk: Audio chunk
        """
        # AgentHook doesn't directly process audio chunks
        pass
    
    async def on_transcript_ready(self, text: str, chunk: AudioChunk) -> None:
        """Handle transcript ready event.
        
        Args:
            text: Transcribed text
            chunk: Original audio chunk
        """
        if not self.is_enabled or not self.forward_transcripts or not text.strip():
            return
            
        try:
            # Generate metadata if callback provided
            metadata = None
            if self.metadata_callback:
                try:
                    if asyncio.iscoroutinefunction(self.metadata_callback):
                        metadata = await self.metadata_callback(chunk)
                    else:
                        metadata = self.metadata_callback(chunk)
                except Exception as e:
                    logger.error(f"Metadata callback failed: {e}")
                    
            # Send transcript to agent
            await self.protocol.send_transcript(
                user_id=chunk.user_id,
                user_name=chunk.user_name,
                text=text,
                metadata=metadata
            )
            
            self._transcripts_sent += 1
            logger.debug(f"Sent transcript to agent: {chunk.user_name}: {text}")
            
        except Exception as e:
            self._errors += 1
            logger.error(f"Failed to send transcript to agent: {e}")
    
    async def on_speaking_start(self, user_id: int, user_name: str) -> None:
        """Handle speaking start event.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        if not self.is_enabled or not self.forward_events:
            return
            
        try:
            await self.protocol.send_event(
                event_type="speaking_start",
                data={
                    "user_id": user_id,
                    "user_name": user_name
                }
            )
            
            self._events_sent += 1
            logger.debug(f"Sent speaking_start event to agent: {user_name}")
            
        except Exception as e:
            self._errors += 1
            logger.error(f"Failed to send speaking_start event to agent: {e}")
    
    async def on_speaking_stop(self, user_id: int, user_name: str) -> None:
        """Handle speaking stop event.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        if not self.is_enabled or not self.forward_events:
            return
            
        try:
            await self.protocol.send_event(
                event_type="speaking_stop",
                data={
                    "user_id": user_id,
                    "user_name": user_name
                }
            )
            
            self._events_sent += 1
            logger.debug(f"Sent speaking_stop event to agent: {user_name}")
            
        except Exception as e:
            self._errors += 1
            logger.error(f"Failed to send speaking_stop event to agent: {e}")
            
    async def on_user_join(self, user_id: int, user_name: str) -> None:
        """Handle user join event.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        if not self.is_enabled or not self.forward_events:
            return
            
        try:
            await self.protocol.send_event(
                event_type="user_join",
                data={
                    "user_id": user_id,
                    "user_name": user_name
                }
            )
            
            self._events_sent += 1
            logger.debug(f"Sent user_join event to agent: {user_name}")
            
        except Exception as e:
            self._errors += 1
            logger.error(f"Failed to send user_join event to agent: {e}")
            
    async def on_user_leave(self, user_id: int, user_name: str) -> None:
        """Handle user leave event.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        if not self.is_enabled or not self.forward_events:
            return
            
        try:
            await self.protocol.send_event(
                event_type="user_leave",
                data={
                    "user_id": user_id,
                    "user_name": user_name
                }
            )
            
            self._events_sent += 1
            logger.debug(f"Sent user_leave event to agent: {user_name}")
            
        except Exception as e:
            self._errors += 1
            logger.error(f"Failed to send user_leave event to agent: {e}")
            
    def get_statistics(self) -> Dict[str, Any]:
        """Get agent hook statistics.
        
        Returns:
            Dictionary with hook statistics
        """
        return {
            "transcripts_sent": self._transcripts_sent,
            "events_sent": self._events_sent,
            "errors": self._errors,
            "protocol": type(self.protocol).__name__,
            "forward_transcripts": self.forward_transcripts,
            "forward_events": self.forward_events
        }
        
    async def cleanup(self) -> None:
        """Cleanup agent hook resources."""
        try:
            # Cleanup protocol
            await self.protocol.cleanup()
            
            # Log statistics
            stats = self.get_statistics()
            logger.info(
                f"AgentHook cleanup - Sent {stats['transcripts_sent']} transcripts "
                f"and {stats['events_sent']} events with {stats['errors']} errors"
            )
            
        except Exception as e:
            logger.error(f"Error during AgentHook cleanup: {e}")
            
    def __str__(self) -> str:
        """String representation."""
        return (
            f"AgentHook(protocol={type(self.protocol).__name__}, "
            f"transcripts={self._transcripts_sent}, events={self._events_sent}, "
            f"enabled={self.is_enabled})"
        )
