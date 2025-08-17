"""Transcription providers for TranscriptionHook."""

import asyncio
import logging
import os
import tempfile
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict, Any, List

from ..types import AudioChunk


logger = logging.getLogger(__name__)


class TranscriptionProvider(ABC):
    """Abstract base class for transcription providers."""
    
    @abstractmethod
    async def transcribe(self, audio_chunk: AudioChunk) -> str:
        """Transcribe an audio chunk.
        
        Args:
            audio_chunk: Audio chunk to transcribe
            
        Returns:
            Transcribed text
        """
        pass
        
    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup provider resources."""
        pass


class WhisperProvider(TranscriptionProvider):
    """OpenAI Whisper transcription provider."""
    
    def __init__(self, model_name: str = "base", device: str = "cpu"):
        """Initialize Whisper provider.
        
        Args:
            model_name: Whisper model name (tiny, base, small, medium, large)
            device: Device to run on (cpu, cuda)
        """
        self.model_name = model_name
        self.device = device
        self.model = None
        
    async def initialize(self) -> None:
        """Initialize the Whisper model."""
        try:
            import whisper
            self.model = whisper.load_model(self.model_name, device=self.device)
            logger.info(f"Whisper model '{self.model_name}' loaded on {self.device}")
            
        except ImportError:
            raise ImportError("openai-whisper package is required for WhisperProvider")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
            
    async def transcribe(self, audio_chunk: AudioChunk) -> str:
        """Transcribe audio chunk using Whisper.
        
        Args:
            audio_chunk: Audio chunk to transcribe
            
        Returns:
            Transcribed text
        """
        if not self.model:
            raise RuntimeError("Whisper model not initialized")
            
        try:
            # Convert audio data to temporary file for Whisper
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                # Write WAV file
                with wave.open(temp_file.name, 'wb') as wav_file:
                    wav_file.setnchannels(audio_chunk.channels)
                    wav_file.setsampwidth(2)  # 16-bit
                    wav_file.setframerate(audio_chunk.sample_rate)
                    wav_file.writeframes(audio_chunk.audio_data)
                    
                # Transcribe
                result = self.model.transcribe(temp_file.name)
                
                # Cleanup temp file
                os.unlink(temp_file.name)
                
                return result.get("text", "").strip()
                
        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")
            return ""
            
    async def cleanup(self) -> None:
        """Cleanup Whisper resources."""
        self.model = None
        logger.info("Whisper provider cleanup completed")


class GoogleSpeechProvider(TranscriptionProvider):
    """Google Cloud Speech-to-Text transcription provider."""
    
    def __init__(self, 
                 language_code: str = "en-US",
                 credentials_path: Optional[str] = None,
                 sample_rate_hertz: int = 16000,
                 enable_automatic_punctuation: bool = True,
                 model: str = "default"):
        """Initialize Google Speech provider.
        
        Args:
            language_code: Language code (e.g., 'en-US')
            credentials_path: Path to Google Cloud credentials JSON file
            sample_rate_hertz: Audio sample rate in Hz
            enable_automatic_punctuation: Enable automatic punctuation
            model: Speech recognition model (default, command_and_search, phone_call, video)
        """
        self.language_code = language_code
        self.credentials_path = credentials_path
        self.sample_rate_hertz = sample_rate_hertz
        self.enable_automatic_punctuation = enable_automatic_punctuation
        self.model = model
        self.client = None
        
    async def initialize(self) -> None:
        """Initialize the Google Speech client."""
        try:
            # Import Google Cloud Speech in the method to avoid dependency issues
            from google.cloud import speech
            from google.cloud.speech import SpeechClient
            
            # Set credentials if provided
            if self.credentials_path:
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.credentials_path
                
            # Create client
            self.client = SpeechClient()
            logger.info(f"Google Speech client initialized (language={self.language_code})")
            
        except ImportError:
            raise ImportError("google-cloud-speech package is required for GoogleSpeechProvider")
        except Exception as e:
            logger.error(f"Failed to initialize Google Speech client: {e}")
            raise
            
    async def transcribe(self, audio_chunk: AudioChunk) -> str:
        """Transcribe audio chunk using Google Speech-to-Text.
        
        Args:
            audio_chunk: Audio chunk to transcribe
            
        Returns:
            Transcribed text
        """
        if not self.client:
            raise RuntimeError("Google Speech client not initialized")
            
        try:
            from google.cloud import speech
            
            # Run in executor to avoid blocking
            return await asyncio.to_thread(
                self._sync_transcribe, 
                audio_chunk.audio_data,
                audio_chunk.sample_rate or self.sample_rate_hertz
            )
                
        except Exception as e:
            logger.error(f"Google Speech transcription failed: {e}")
            return ""
            
    def _sync_transcribe(self, audio_data: bytes, sample_rate: int) -> str:
        """Synchronous transcription using Google Speech-to-Text.
        
        Args:
            audio_data: Raw audio data
            sample_rate: Audio sample rate in Hz
            
        Returns:
            Transcribed text
        """
        from google.cloud import speech
        
        # Create RecognitionAudio
        audio = speech.RecognitionAudio(content=audio_data)
        
        # Create RecognitionConfig
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=sample_rate,
            language_code=self.language_code,
            model=self.model,
            enable_automatic_punctuation=self.enable_automatic_punctuation,
            audio_channel_count=1  # Mono
        )
        
        # Perform transcription
        response = self.client.recognize(config=config, audio=audio)
        
        # Extract results
        transcripts = []
        for result in response.results:
            transcripts.append(result.alternatives[0].transcript)
            
        return ' '.join(transcripts)
            
    async def cleanup(self) -> None:
        """Cleanup Google Speech resources."""
        self.client = None
        logger.info("Google Speech provider cleanup completed")


class AzureSpeechProvider(TranscriptionProvider):
    """Microsoft Azure Speech-to-Text transcription provider."""
    
    def __init__(self, 
                 subscription_key: str,
                 region: str,
                 language: str = "en-US",
                 profanity_option: str = "masked",
                 endpoint: Optional[str] = None):
        """Initialize Azure Speech provider.
        
        Args:
            subscription_key: Azure subscription key
            region: Azure region
            language: Speech language
            profanity_option: Profanity handling (raw, masked, removed)
            endpoint: Custom endpoint URI
        """
        self.subscription_key = subscription_key
        self.region = region
        self.language = language
        self.profanity_option = profanity_option
        self.endpoint = endpoint
        self.speech_config = None
        self.audio_config = None
        
    async def initialize(self) -> None:
        """Initialize the Azure Speech SDK."""
        try:
            import azure.cognitiveservices.speech as speechsdk
            
            # Create speech config
            self.speech_config = speechsdk.SpeechConfig(
                subscription=self.subscription_key, 
                region=self.region
            )
            
            # Set speech recognition language
            self.speech_config.speech_recognition_language = self.language
            
            # Set profanity option
            if self.profanity_option == "masked":
                self.speech_config.set_profanity(speechsdk.ProfanityOption.Masked)
            elif self.profanity_option == "removed":
                self.speech_config.set_profanity(speechsdk.ProfanityOption.Removed)
            else:  # "raw"
                self.speech_config.set_profanity(speechsdk.ProfanityOption.Raw)
                
            # Set custom endpoint if provided
            if self.endpoint:
                self.speech_config.endpoint_id = self.endpoint
                
            logger.info(f"Azure Speech SDK initialized (region={self.region}, language={self.language})")
            
        except ImportError:
            raise ImportError("azure-cognitiveservices-speech package is required for AzureSpeechProvider")
        except Exception as e:
            logger.error(f"Failed to initialize Azure Speech SDK: {e}")
            raise
            
    async def transcribe(self, audio_chunk: AudioChunk) -> str:
        """Transcribe audio chunk using Azure Speech-to-Text.
        
        Args:
            audio_chunk: Audio chunk to transcribe
            
        Returns:
            Transcribed text
        """
        if not self.speech_config:
            raise RuntimeError("Azure Speech SDK not initialized")
            
        try:
            import azure.cognitiveservices.speech as speechsdk
            
            # Create temporary WAV file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                # Write WAV file
                with wave.open(temp_file.name, 'wb') as wav_file:
                    wav_file.setnchannels(audio_chunk.channels)
                    wav_file.setsampwidth(2)  # 16-bit
                    wav_file.setframerate(audio_chunk.sample_rate)
                    wav_file.writeframes(audio_chunk.audio_data)
                    
                # Create audio config from file
                audio_config = speechsdk.audio.AudioConfig(filename=temp_file.name)
                
                # Create speech recognizer
                speech_recognizer = speechsdk.SpeechRecognizer(
                    speech_config=self.speech_config, 
                    audio_config=audio_config
                )
                
                # Run recognition as a future to work with asyncio
                result_future = asyncio.Future()
                
                # Define callbacks
                def recognized_cb(evt):
                    result_future.set_result(evt.result.text)
                    
                def canceled_cb(evt):
                    result_future.set_exception(Exception(f"Recognition canceled: {evt.result.reason}"))
                    
                def error_cb(evt):
                    result_future.set_exception(Exception(f"Recognition error: {evt}"))
                    
                # Connect callbacks
                speech_recognizer.recognized.connect(recognized_cb)
                speech_recognizer.canceled.connect(canceled_cb)
                speech_recognizer.session_stopped.connect(lambda evt: print("Session stopped"))
                speech_recognizer.session_started.connect(lambda evt: print("Session started"))
                
                # Start recognition
                speech_recognizer.start_continuous_recognition()
                
                # Wait for result with timeout
                try:
                    result = await asyncio.wait_for(result_future, timeout=30.0)
                    return result
                finally:
                    # Stop recognition and cleanup
                    speech_recognizer.stop_continuous_recognition()
                    os.unlink(temp_file.name)
                
        except Exception as e:
            logger.error(f"Azure Speech transcription failed: {e}")
            return ""
            
    async def cleanup(self) -> None:
        """Cleanup Azure Speech resources."""
        self.speech_config = None
        self.audio_config = None
        logger.info("Azure Speech provider cleanup completed")
