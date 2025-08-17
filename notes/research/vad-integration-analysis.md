# VAD Integration Analysis for Discord Voice Client

## Executive Summary

**Recommendation: Start with Silero VAD with WebRTC fallback**

Based on our current architecture analysis, **Silero VAD** is the optimal choice for our Discord voice client because:

1. **Perfect fit for real-time processing** - <1ms per 30ms chunk
2. **No GPU dependency** - Runs efficiently on CPU-only systems
3. **High accuracy** - Neural network based, production-grade quality
4. **Seamless integration** - Matches our existing async architecture
5. **Reasonable resource usage** - ~50MB memory footprint

## Integration Complexity Analysis

### Silero VAD - **EASIEST to integrate** ✅

**Why it's easiest:**
- **Matches our architecture**: Already designed for numpy arrays (our AudioProcessor outputs numpy)
- **Async-friendly**: No blocking operations, perfect for our asyncio design
- **Drop-in replacement**: Implements our `VADProcessor` protocol perfectly
- **No external dependencies**: Self-contained model loading

**Integration steps:**
```python
# 1. Install (simple)
pip install torch torchaudio

# 2. Implement (straightforward)
class SileroVAD(VADProcessor):
    async def initialize(self):
        self.model = torch.jit.load('silero_vad.jit')
    
    async def process_frame(self, audio_data: np.ndarray) -> bool:
        with torch.no_grad():
            speech_prob = self.model(torch.from_numpy(audio_data))
            return speech_prob.item() > self.threshold
```

### WebRTC VAD - **SIMPLE but limited** ⚠️

**Why it's simple but not ideal:**
- **Very easy to implement** - 3 lines of code
- **But requires audio format conversion** - Needs specific frame sizes
- **Less accurate** - May miss subtle speech or trigger on noise
- **Perfect as fallback** - When Silero fails or unavailable

**Integration considerations:**
```python
# Requires specific frame durations (10, 20, or 30ms)
# Our current architecture uses variable frame sizes
# Would need frame buffering/chunking logic
```

### Pyannote VAD - **COMPLEX and overkill** ❌

**Why it's too complex:**
- **Authentication required** - HuggingFace tokens
- **Heavy dependencies** - Large model downloads
- **Designed for batch processing** - Not optimized for real-time
- **GPU recommended** - Performance issues on CPU-only

## Current Architecture Compatibility

Looking at our `AudioStreamManager.process_audio_frame()` method:

```python
# Current flow (from manager.py)
audio_array = self.audio_processor.bytes_to_numpy(audio_data)
is_speech = await self.vad_processor.process_frame(audio_array)
```

**Silero VAD compatibility: PERFECT** ✅
- Takes numpy arrays ✅
- Returns boolean/probability ✅
- Async-compatible ✅
- No blocking operations ✅

**WebRTC VAD compatibility: REQUIRES ADAPTATION** ⚠️
- Takes raw bytes (not numpy) ❌
- Requires specific frame sizes ❌
- Synchronous processing ✅
- Would need wrapper layer ⚠️

## Resource Impact Analysis

### Memory Usage
```
Current system:     ~10MB (base components)
With Silero VAD:    ~60MB (+50MB for model)
With WebRTC VAD:    ~11MB (+1MB)
```

### CPU Usage (per audio frame)
```
Silero VAD:   ~0.5ms processing time
WebRTC VAD:   ~0.1ms processing time
Discord frames arrive every ~20ms
```

**Conclusion**: Both are well within acceptable limits for real-time processing.

## Implementation Strategy

### Phase 1: Silero VAD Implementation
```python
# src/discord_voice/vad/silero.py
class SileroVAD(BaseVAD):
    """High-accuracy neural VAD using Silero models."""
    
    def __init__(self, config: VADConfig):
        super().__init__(config)
        self.model = None
        self.threshold = config.silero_threshold
    
    async def initialize(self) -> None:
        """Load Silero VAD model."""
        # Download and load model
        self.model = torch.jit.load('silero_vad.jit')
        self.model.eval()
    
    async def process_frame(self, audio_data: np.ndarray) -> bool:
        """Process audio frame for speech detection."""
        # Convert to torch tensor
        audio_tensor = torch.from_numpy(audio_data).float()
        
        # Run inference
        with torch.no_grad():
            speech_prob = self.model(audio_tensor)
            
        return speech_prob.item() > self.threshold
```

### Phase 2: WebRTC Fallback
```python
# src/discord_voice/vad/webrtc.py
class WebRTCVAD(BaseVAD):
    """Lightweight VAD using WebRTC algorithm."""
    
    def __init__(self, config: VADConfig):
        super().__init__(config)
        self.vad = webrtcvad.Vad(config.webrtc_aggressiveness)
        self.frame_buffer = bytearray()
        self.frame_size = self._calculate_frame_size()
    
    async def process_frame(self, audio_data: np.ndarray) -> bool:
        """Process audio frame for speech detection."""
        # Convert numpy back to bytes (WebRTC needs raw PCM)
        audio_bytes = (audio_data * 32767).astype(np.int16).tobytes()
        
        # Buffer frames to required size
        self.frame_buffer.extend(audio_bytes)
        
        if len(self.frame_buffer) >= self.frame_size:
            frame = bytes(self.frame_buffer[:self.frame_size])
            self.frame_buffer = self.frame_buffer[self.frame_size:]
            
            return self.vad.is_speech(frame, 16000)
            
        return False  # Not enough data yet
```

### Phase 3: Adaptive VAD Manager
```python
# src/discord_voice/vad/adaptive.py
class AdaptiveVAD(VADProcessor):
    """Adaptive VAD that switches between implementations."""
    
    def __init__(self, config: VADConfig):
        self.primary = SileroVAD(config)
        self.fallback = WebRTCVAD(config)
        self.use_fallback = False
    
    async def process_frame(self, audio_data: np.ndarray) -> bool:
        try:
            if not self.use_fallback:
                return await self.primary.process_frame(audio_data)
        except Exception as e:
            logger.warning(f"Silero VAD failed, switching to WebRTC: {e}")
            self.use_fallback = True
            
        return await self.fallback.process_frame(audio_data)
```

## Next Steps Recommendation

1. **Start with Silero VAD** - Implement `src/discord_voice/vad/silero.py`
2. **Test integration** - Verify it works with existing AudioStreamManager
3. **Add WebRTC fallback** - For robustness and low-resource scenarios
4. **Performance testing** - Measure actual resource usage in Discord environment

## Configuration Updates Needed

```python
# Add to VADConfig in types.py
@dataclass
class VADConfig:
    # ... existing fields ...
    
    # Silero-specific
    silero_threshold: float = 0.5
    silero_model_path: Optional[str] = None
    
    # WebRTC-specific  
    webrtc_aggressiveness: int = 3
    webrtc_frame_duration_ms: int = 30
```

This analysis shows that **Silero VAD is clearly the best starting point** - it's the easiest to integrate with our existing architecture while providing the best performance characteristics for a Discord voice client.
