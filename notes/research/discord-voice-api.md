# Discord Voice API Research

## Voice Connections Overview

Discord voice connections operate similarly to Gateway connections but use:
- **WebSocket connection** for control messages
- **Separate UDP connection** for audio data transmission
- **Different payload structure** compared to regular Gateway API

## Key Components

### 1. Voice WebSocket Protocol
- **Endpoint**: Obtained from voice server info in Gateway events
- **Authentication**: Uses session_id and token from voice state updates
- **Opcodes**: Different set of opcodes for voice-specific operations
- **Heartbeat**: Required to maintain connection

### 2. Voice UDP Protocol
- **Audio Transmission**: Raw audio data sent via UDP
- **Packet Structure**: RTP-like packets with sequence numbers
- **Encryption**: Audio data is encrypted using secretbox
- **Discovery**: IP discovery process for NAT traversal

### 3. Audio Formats
- **Opus Encoding**: Discord uses Opus codec for audio compression
- **Sample Rate**: 48kHz sample rate
- **Channels**: Stereo (2 channels) support
- **Frame Size**: 20ms frames (960 samples at 48kHz)

## Voice Receiving Capabilities

### Current State
- **Official Support**: Discord API doesn't officially support voice receiving in bots
- **Community Solutions**: Several community-developed solutions exist
- **Technical Feasibility**: Receiving is technically possible by parsing UDP packets

### Key Libraries

#### 1. discord-ext-voice-recv
- **Repository**: https://github.com/imayhaveborkedit/discord-ext-voice-recv
- **Features**:
  - AudioSink system (mirror of AudioSource)
  - Speaking state detection
  - Multiple built-in sinks (WaveSink, FFmpegSink, etc.)
  - Event system for voice events
  - User filtering and conditional processing
- **Compatibility**: Works with discord.py
- **Status**: Active but marked as "not feature complete"

#### 2. Pycord Voice Receiving
- **Built-in Support**: Pycord has native voice receiving capabilities
- **Features**:
  - start_recording() method
  - Callback-based processing
  - Built-in sink support
- **Documentation**: https://guide.pycord.dev/voice/receiving

## Technical Implementation Details

### Voice Packet Structure
- **RTP Header**: 12-byte header with sequence and timestamp
- **SSRC**: Source identifier to map packets to users
- **Payload**: Encrypted Opus audio data
- **Extension**: Optional RTP extensions

### Speaking States
- **Voice Activity**: Indicates when user is transmitting audio
- **Priority Speaker**: Special speaking mode
- **Speaking Events**: on_speaking_start, on_speaking_stop

### Audio Processing Pipeline
1. **Packet Reception**: Receive UDP packets from Discord
2. **Decryption**: Decrypt audio payload using shared secret
3. **Opus Decoding**: Decode Opus data to PCM
4. **User Mapping**: Map packets to Discord users via SSRC
5. **Processing**: Apply filters, VAD, chunking, etc.

## Voice Activity Detection Integration

### WebRTC VAD
- **Google's Implementation**: Lightweight, fast VAD
- **Python Bindings**: Available via py-webrtcvad
- **Performance**: ~1ms processing time per chunk
- **Accuracy**: Good for general speech detection

### Silero VAD
- **Neural Network Based**: More accurate than traditional methods
- **Performance**: <1ms per 30ms chunk on CPU
- **Enterprise Grade**: Production-ready quality
- **Models**: Multiple models for different use cases

### Integration Approaches
1. **Real-time Processing**: Apply VAD to incoming audio chunks
2. **Buffering Strategy**: Use VAD to determine chunk boundaries
3. **Multi-speaker VAD**: Per-user VAD processing
4. **Configurable Thresholds**: Adjustable sensitivity settings

## Event System Architecture

### Discord Events
- **voice_state_update**: User joins/leaves/mutes
- **speaking**: User starts/stops speaking
- **voice_member_connect/disconnect**: Connection events

### Custom Events (from discord-ext-voice-recv)
- **on_voice_member_speaking_start/stop**: Voice activity events
- **on_voice_member_video_state_update**: Video state changes
- **on_voice_rtcp_packet**: RTCP packet events

### Proposed Event System
```python
# Speech detection events
on_speech_start(user, audio_chunk)
on_speech_end(user, audio_chunk, duration)

# Processing events
on_audio_chunk_ready(user, file_path, metadata)
on_transcription_requested(user, audio_file)

# Agent hooks
on_voice_event(event_type, user, data)
```

## Real-time Transcription Pipeline

### VoiceStreamAI Approach
- **WebSocket Server**: Python server for audio processing
- **VAD Integration**: Huggingface VAD models
- **Whisper Processing**: Faster-Whisper for transcription
- **Chunk-based**: Configurable chunk lengths with silence detection
- **Client Configuration**: Per-client settings for processing

### Key Insights
1. **Buffering Strategy**: Balance between latency and accuracy
2. **Silence Handling**: Minimum silence offset to capture complete utterances
3. **Dynamic Management**: Per-client buffer management
4. **Context Preservation**: Avoid cutting words at chunk boundaries

## Implementation Challenges

### 1. Audio Chunk Size
- **Too Small**: Loss of context, reduced accuracy
- **Too Large**: Increased latency
- **Solution**: VAD-driven dynamic chunking

### 2. Multi-speaker Synchronization
- **Challenge**: Multiple speakers talking simultaneously
- **Solution**: Per-speaker processing pipelines
- **Timestamping**: Accurate timestamp management

### 3. Latency vs Accuracy Trade-offs
- **Real-time Requirements**: <500ms end-to-end latency
- **Accuracy Needs**: Complete utterance capture
- **Solution**: Configurable processing strategies

### 4. File Management
- **Temporary Files**: Efficient creation and cleanup
- **Storage**: Configurable storage backends
- **Naming**: Consistent file naming conventions

## Recommended Architecture

### Core Components
1. **DiscordVoiceClient**: Main client for Discord voice connections
2. **AudioStreamManager**: Manages individual speaker streams
3. **VADProcessor**: Voice activity detection processing
4. **ChunkManager**: Smart audio chunking based on speech events
5. **EventDispatcher**: Event system for external integrations
6. **FileManager**: Temporary file management for transcription

### Processing Pipeline
```
Discord Voice → Audio Reception → User Separation → VAD Processing → 
Chunk Creation → File Output → Event Dispatch → Transcription/Agents
```

### Configuration System
```python
config = {
    'vad': {
        'type': 'silero',  # or 'webrtc'
        'threshold': 0.5,
        'min_speech_duration': 0.1,
        'min_silence_duration': 0.5
    },
    'chunking': {
        'strategy': 'vad_based',  # or 'fixed_time'
        'max_chunk_duration': 30.0,
        'silence_timeout': 2.0
    },
    'output': {
        'format': 'wav',  # or 'opus', 'mp3'
        'sample_rate': 16000,
        'temp_dir': '/tmp/discord_voice'
    }
}
```

## Next Steps

1. **Prototype Development**: Start with discord-ext-voice-recv as base
2. **VAD Integration**: Implement Silero VAD for speech detection
3. **Event System**: Design comprehensive event system
4. **File Management**: Implement efficient temporary file handling
5. **Testing**: Develop test suite for various scenarios
6. **Documentation**: Create comprehensive API documentation
7. **Packaging**: Prepare for PyPI distribution