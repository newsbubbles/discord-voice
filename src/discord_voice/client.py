"""Main Discord Voice Client implementation."""

import asyncio
import logging
from typing import Dict, List, Optional

import discord
from discord.ext import voice_recv

from .audio import AudioStreamManager
from .hooks import BaseHook
from .types import ClientConfig, VoiceEvent
from .vad import create_vad_processor


logger = logging.getLogger(__name__)


class DiscordVoiceClient:
    """Intelligent Discord voice client with VAD and audio processing.
    
    Provides:
    - Individual speaker stream separation
    - Voice activity detection
    - Event-driven audio chunking
    - Hook system for transcription and processing
    """
    
    def __init__(self, config: ClientConfig):
        """Initialize the Discord Voice Client.
        
        Args:
            config: Client configuration
        """
        self.config = config
        self._client: Optional[discord.Client] = None
        self._voice_client: Optional[discord.VoiceClient] = None
        self._audio_manager: Optional[AudioStreamManager] = None
        self._vad_processor = None
        self._hooks: List[BaseHook] = []
        self._is_connected = False
        self._is_running = False
        self._background_tasks: List[asyncio.Task] = []
        
        # Setup intents
        intents = discord.Intents.default()
        intents.guilds = True
        intents.voice_states = True
        
        self._client = discord.Client(intents=intents)
        self._setup_event_handlers()
        
    def _setup_event_handlers(self) -> None:
        """Setup Discord event handlers."""
        if not self._client:
            return
            
        @self._client.event
        async def on_ready():
            logger.info(f"Discord client logged in as {self._client.user}")
            await self._auto_connect()
            
        @self._client.event
        async def on_voice_state_update(member, before, after):
            if member.bot:
                return
                
            # Handle user joining/leaving voice channel
            if before.channel != after.channel:
                if after.channel and after.channel.id == self.config.channel_id:
                    await self._emit_event(VoiceEvent.USER_JOIN, {
                        "user_id": member.id,
                        "user_name": member.display_name
                    })
                elif before.channel and before.channel.id == self.config.channel_id:
                    await self._emit_event(VoiceEvent.USER_LEAVE, {
                        "user_id": member.id,
                        "user_name": member.display_name
                    })
                    
    async def _auto_connect(self) -> None:
        """Automatically connect to the configured voice channel."""
        try:
            guild = self._client.get_guild(self.config.guild_id)
            if not guild:
                logger.error(f"Guild {self.config.guild_id} not found")
                return
                
            channel = guild.get_channel(self.config.channel_id)
            if not channel or not isinstance(channel, discord.VoiceChannel):
                logger.error(f"Voice channel {self.config.channel_id} not found")
                return
                
            await self.connect_to_channel(channel)
            
        except Exception as e:
            logger.error(f"Failed to auto-connect: {e}")
            
    async def connect_to_channel(self, channel: discord.VoiceChannel) -> None:
        """Connect to a Discord voice channel.
        
        Args:
            channel: Discord voice channel to connect to
        """
        if self._is_connected:
            logger.warning("Already connected to a voice channel")
            return
            
        try:
            # Connect with voice receiving enabled
            self._voice_client = await channel.connect(
                cls=voice_recv.VoiceRecvClient,
                self_deaf=True  # We don't need to hear other bots
            )
            
            logger.info(f"Connected to voice channel: {channel.name}")
            
            # Initialize VAD processor
            self._vad_processor = create_vad_processor(self.config.vad_config)
            await self._vad_processor.initialize()
            
            # Initialize audio stream manager
            self._audio_manager = AudioStreamManager(
                vad_processor=self._vad_processor,
                audio_format=self.config.audio_format,
                max_concurrent_users=self.config.max_concurrent_users
            )
            
            # Register audio manager callbacks
            self._audio_manager.on_chunk_ready = self._on_chunk_ready
            self._audio_manager.on_speaking_start = self._on_speaking_start
            self._audio_manager.on_speaking_stop = self._on_speaking_stop
            
            # Start receiving audio
            await self._start_receiving()
            
            self._is_connected = True
            
        except Exception as e:
            logger.error(f"Failed to connect to voice channel: {e}")
            raise
            
    async def _start_receiving(self) -> None:
        """Start receiving audio from Discord."""
        if not self._voice_client or not self._audio_manager:
            return
            
        # Setup audio sink
        sink = voice_recv.AudioSink()
        
        @sink.listener()
        async def on_audio(user, audio_data):
            """Handle incoming audio data."""
            if user and not user.bot:
                await self._audio_manager.process_user_audio(
                    user_id=user.id,
                    user_name=user.display_name,
                    audio_data=audio_data.raw_data
                )
                
        # Start receiving
        self._voice_client.listen(sink)
        logger.info("Started receiving audio")
        
    async def _on_chunk_ready(self, chunk) -> None:
        """Handle audio chunk ready event."""
        await self._emit_event(VoiceEvent.CHUNK_READY, {"chunk": chunk})
        
        # Process through hooks
        for hook in self._hooks:
            try:
                await hook.on_chunk_ready(chunk)
            except Exception as e:
                logger.error(f"Hook {type(hook).__name__} failed on chunk_ready: {e}")
                
    async def _on_speaking_start(self, user_id: int, user_name: str) -> None:
        """Handle speaking start event."""
        await self._emit_event(VoiceEvent.SPEAKING_START, {
            "user_id": user_id,
            "user_name": user_name
        })
        
        for hook in self._hooks:
            try:
                await hook.on_speaking_start(user_id, user_name)
            except Exception as e:
                logger.error(f"Hook {type(hook).__name__} failed on speaking_start: {e}")
                
    async def _on_speaking_stop(self, user_id: int, user_name: str) -> None:
        """Handle speaking stop event."""
        await self._emit_event(VoiceEvent.SPEAKING_STOP, {
            "user_id": user_id,
            "user_name": user_name
        })
        
        for hook in self._hooks:
            try:
                await hook.on_speaking_stop(user_id, user_name)
            except Exception as e:
                logger.error(f"Hook {type(hook).__name__} failed on speaking_stop: {e}")
                
    async def _emit_event(self, event: VoiceEvent, data: Dict) -> None:
        """Emit a voice event."""
        logger.debug(f"Event: {event.value} - {data}")
        
    def add_hook(self, hook: BaseHook) -> None:
        """Add a processing hook.
        
        Args:
            hook: Hook instance to add
        """
        self._hooks.append(hook)
        logger.info(f"Added hook: {type(hook).__name__}")
        
    def remove_hook(self, hook: BaseHook) -> None:
        """Remove a processing hook.
        
        Args:
            hook: Hook instance to remove
        """
        if hook in self._hooks:
            self._hooks.remove(hook)
            logger.info(f"Removed hook: {type(hook).__name__}")
            
    async def start(self) -> None:
        """Start the Discord voice client."""
        if self._is_running:
            logger.warning("Client is already running")
            return
            
        try:
            self._is_running = True
            logger.info("Starting Discord voice client...")
            
            # Start the Discord client
            await self._client.start(self.config.bot_token)
            
        except Exception as e:
            logger.error(f"Failed to start client: {e}")
            self._is_running = False
            raise
            
    async def stop(self) -> None:
        """Stop the Discord voice client."""
        if not self._is_running:
            return
            
        logger.info("Stopping Discord voice client...")
        
        try:
            # Cancel background tasks
            for task in self._background_tasks:
                if not task.done():
                    task.cancel()
                    
            if self._background_tasks:
                await asyncio.gather(*self._background_tasks, return_exceptions=True)
                
            # Cleanup hooks
            for hook in self._hooks:
                try:
                    await hook.cleanup()
                except Exception as e:
                    logger.error(f"Error cleaning up hook {type(hook).__name__}: {e}")
                    
            # Cleanup audio manager
            if self._audio_manager:
                await self._audio_manager.cleanup()
                
            # Cleanup VAD processor
            if self._vad_processor:
                await self._vad_processor.cleanup()
                
            # Disconnect from voice
            if self._voice_client:
                await self._voice_client.disconnect()
                
            # Close Discord client
            if self._client and not self._client.is_closed():
                await self._client.close()
                
        except Exception as e:
            logger.error(f"Error during shutdown: {e}")
            
        finally:
            self._is_running = False
            self._is_connected = False
            logger.info("Discord voice client stopped")
            
    async def __aenter__(self):
        """Async context manager entry."""
        await self.start()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.stop()
        
    @property
    def is_connected(self) -> bool:
        """Check if connected to voice channel."""
        return self._is_connected
        
    @property
    def is_running(self) -> bool:
        """Check if client is running."""
        return self._is_running
        
    @property
    def current_users(self) -> Dict[int, str]:
        """Get currently tracked users."""
        if self._audio_manager:
            return self._audio_manager.get_active_users()
        return {}
