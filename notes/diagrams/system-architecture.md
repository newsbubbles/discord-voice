# Discord Voice Client - System Architecture

## High-Level System Overview

```mermaid
graph TB
    subgraph "Discord Voice Channel"
        DC[Discord Client]
        VR[Voice Recv Client]
    end
    
    subgraph "Audio Processing Pipeline"
        AS[Audio Sink]
        ASM[Audio Stream Manager]
        AP[Audio Processor]
        VAD[VAD Processor]
        UB[User Audio Buffers]
    end
    
    subgraph "Output Systems"
        TC[Transcription Client]
        FS[File Storage]
        WH[Webhooks/Events]
        AG[Agent Integration]
    end
    
    DC --> VR
    VR --> AS
    AS --> ASM
    ASM --> AP
    ASM --> VAD
    ASM --> UB
    
    UB --> TC
    UB --> FS
    ASM --> WH
    WH --> AG
    
    classDef discord fill:#5865F2,stroke:#4752C4,color:#fff
    classDef processing fill:#57F287,stroke:#43B581,color:#000
    classDef output fill:#FEE75C,stroke:#F1C40F,color:#000
    
    class DC,VR discord
    class AS,ASM,AP,VAD,UB processing
    class TC,FS,WH,AG output
```

## Audio Processing Flow

```mermaid
sequenceDiagram
    participant DC as Discord Client
    participant VR as VoiceRecvClient
    participant AS as AudioSink
    participant ASM as AudioStreamManager
    participant VAD as VAD Processor
    participant UB as UserAudioBuffer
    participant CB as Callbacks
    
    DC->>VR: Audio stream data
    VR->>AS: write(user, audio_data)
    AS->>ASM: _process_audio_frame(user, data)
    
    ASM->>UB: Get/create user buffer
    ASM->>VAD: process_frame(audio_array)
    VAD-->>ASM: is_speech: bool
    
    alt Speech detected
        ASM->>UB: start_speaking(timestamp)
        ASM->>UB: add_to_current_chunk(audio_data)
        ASM->>CB: emit SPEAKING_START event
    else Silence detected
        ASM->>UB: check silence duration
        alt Silence threshold met
            UB-->>ASM: stop_speaking() -> AudioChunk
            ASM->>CB: emit chunk_callbacks(chunk)
            ASM->>CB: emit SPEAKING_STOP event
        end
    end
    
    alt Force chunk completion
        UB-->>ASM: should_force_chunk() -> true
        UB-->>ASM: stop_speaking() -> AudioChunk
        ASM->>UB: start_speaking() [restart]
        ASM->>CB: emit chunk_callbacks(chunk)
    end
```

## Component Relationships

```mermaid
classDiagram
    class AudioStreamManager {
        +config: ClientConfig
        +vad_processor: VADProcessor
        +user_buffers: Dict[int, UserAudioBuffer]
        +chunk_callbacks: List[callable]
        +start(voice_client)
        +stop()
        +_process_audio_frame(user, data)
    }
    
    class UserAudioBuffer {
        +user_id: int
        +user_name: str
        +is_speaking: bool
        +accumulated_audio: bytearray
        +start_speaking(timestamp)
        +stop_speaking(timestamp)
        +add_to_current_chunk(data)
    }
    
    class VADProcessor {
        <<interface>>
        +process_frame(audio_data) bool
        +cleanup()
    }
    
    class SileroVAD {
        +model: torch.jit.ScriptModule
        +threshold: float
        +process_frame(audio_data) bool
    }
    
    class WebRTCVAD {
        +vad: webrtcvad.Vad
        +aggressiveness: int
        +process_frame(audio_data) bool
    }
    
    class AudioProcessor {
        +format: AudioFormat
        +bytes_to_numpy(data)
        +normalize_audio(data)
        +resample(data, target_rate)
    }
    
    class AudioChunk {
        +user_id: int
        +audio_data: bytes
        +timestamp: datetime
        +duration_ms: int
        +is_complete: bool
        +to_wav_file(path)
    }
    
    AudioStreamManager --> UserAudioBuffer : manages
    AudioStreamManager --> VADProcessor : uses
    AudioStreamManager --> AudioProcessor : uses
    AudioStreamManager --> AudioChunk : creates
    VADProcessor <|-- SileroVAD : implements
    VADProcessor <|-- WebRTCVAD : implements
    UserAudioBuffer --> AudioChunk : produces
```

## VAD Integration Points

```mermaid
graph LR
    subgraph "Audio Input"
        AI[Audio Frame]
        AP[Audio Processor]
    end
    
    subgraph "VAD Processing"
        VAD[VAD Processor]
        SV[Silero VAD]
        WV[WebRTC VAD]
    end
    
    subgraph "State Management"
        UB[User Buffer]
        SM[Speaking State]
        CT[Chunk Timer]
    end
    
    subgraph "Output"
        AC[Audio Chunk]
        EV[Events]
    end
    
    AI --> AP
    AP --> VAD
    VAD --> SV
    VAD --> WV
    VAD --> SM
    SM --> UB
    UB --> CT
    CT --> AC
    SM --> EV
    
    classDef input fill:#E3F2FD,stroke:#1976D2
    classDef vad fill:#F3E5F5,stroke:#7B1FA2
    classDef state fill:#E8F5E8,stroke:#388E3C
    classDef output fill:#FFF3E0,stroke:#F57C00
    
    class AI,AP input
    class VAD,SV,WV vad
    class UB,SM,CT state
    class AC,EV output
```

## Data Flow Architecture

```mermaid
flowchart TD
    subgraph "Discord Layer"
        A[Discord Voice Channel]
        B[VoiceRecvClient]
    end
    
    subgraph "Reception Layer"
        C[DiscordAudioSink]
        D[Raw Audio Frames]
    end
    
    subgraph "Processing Layer"
        E[AudioStreamManager]
        F[AudioProcessor]
        G[VAD Processor]
        H[UserAudioBuffer]
    end
    
    subgraph "State Layer"
        I[Speaking Detection]
        J[Silence Detection]
        K[Chunk Completion]
    end
    
    subgraph "Output Layer"
        L[AudioChunk Objects]
        M[Event Callbacks]
        N[File Export]
        O[Transcription Queue]
    end
    
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    E --> G
    F --> H
    G --> I
    I --> J
    J --> K
    K --> L
    E --> M
    L --> N
    L --> O
    
    classDef discord fill:#5865F2,stroke:#4752C4,color:#fff
    classDef reception fill:#FF6B6B,stroke:#E55656,color:#fff
    classDef processing fill:#4ECDC4,stroke:#45B7AF,color:#000
    classDef state fill:#45B7D1,stroke:#3498DB,color:#fff
    classDef output fill:#96CEB4,stroke:#85C1A3,color:#000
    
    class A,B discord
    class C,D reception
    class E,F,G,H processing
    class I,J,K state
    class L,M,N,O output
```

## Configuration Flow

```mermaid
graph TB
    subgraph "Configuration"
        CC[ClientConfig]
        AF[AudioFormat]
        VC[VADConfig]
    end
    
    subgraph "Initialization"
        ASM[AudioStreamManager]
        VP[VAD Processor]
        AP[Audio Processor]
    end
    
    subgraph "Runtime"
        UB[User Buffers]
        AC[Audio Chunks]
        EV[Events]
    end
    
    CC --> ASM
    AF --> AP
    VC --> VP
    ASM --> UB
    AP --> AC
    VP --> EV
    
    CC -.-> AF
    CC -.-> VC
    ASM -.-> VP
    ASM -.-> AP
```
