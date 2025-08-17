"""Audio chunk utilities and helpers."""

import hashlib
import io
import wave
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..types import AudioChunk


def save_chunk_to_wav(chunk: AudioChunk, output_path: Path) -> Path:
    """Save an audio chunk to a WAV file.
    
    Args:
        chunk: AudioChunk to save
        output_path: Path to save the WAV file
        
    Returns:
        Path to the saved file
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with wave.open(str(output_path), 'wb') as wav_file:
        wav_file.setnchannels(chunk.channels)
        wav_file.setsampwidth(2)  # 16-bit audio
        wav_file.setframerate(chunk.sample_rate)
        wav_file.writeframes(chunk.audio_data)
        
    return output_path


def generate_chunk_filename(chunk: AudioChunk, 
                           prefix: str = "chunk",
                           include_timestamp: bool = True,
                           include_user: bool = True) -> str:
    """Generate a filename for an audio chunk.
    
    Args:
        chunk: AudioChunk to generate filename for
        prefix: Filename prefix
        include_timestamp: Whether to include timestamp in filename
        include_user: Whether to include username in filename
        
    Returns:
        Generated filename (without extension)
    """
    parts = [prefix]
    
    if include_user:
        # Sanitize username for filename
        safe_username = "".join(c for c in chunk.user_name if c.isalnum() or c in "_-")
        parts.append(safe_username)
        
    if include_timestamp:
        timestamp_str = chunk.timestamp.strftime("%Y%m%d_%H%M%S_%f")[:-3]  # milliseconds
        parts.append(timestamp_str)
        
    # Add duration for context
    parts.append(f"{chunk.duration_ms}ms")
    
    return "_".join(parts)


def chunk_to_wav_bytes(chunk: AudioChunk) -> bytes:
    """Convert audio chunk to WAV format bytes.
    
    Args:
        chunk: AudioChunk to convert
        
    Returns:
        WAV format bytes
    """
    buffer = io.BytesIO()
    
    with wave.open(buffer, 'wb') as wav_file:
        wav_file.setnchannels(chunk.channels)
        wav_file.setsampwidth(2)  # 16-bit audio
        wav_file.setframerate(chunk.sample_rate)
        wav_file.writeframes(chunk.audio_data)
        
    return buffer.getvalue()


def calculate_chunk_hash(chunk: AudioChunk) -> str:
    """Calculate a hash for an audio chunk.
    
    Useful for deduplication or tracking chunks.
    
    Args:
        chunk: AudioChunk to hash
        
    Returns:
        SHA256 hash of the chunk data
    """
    hasher = hashlib.sha256()
    hasher.update(chunk.audio_data)
    hasher.update(str(chunk.user_id).encode())
    hasher.update(chunk.timestamp.isoformat().encode())
    return hasher.hexdigest()


def merge_chunks(chunks: list[AudioChunk], 
                gap_threshold_ms: int = 1000) -> list[AudioChunk]:
    """Merge consecutive audio chunks from the same user.
    
    Args:
        chunks: List of AudioChunk objects to merge
        gap_threshold_ms: Maximum gap between chunks to allow merging
        
    Returns:
        List of merged chunks
    """
    if not chunks:
        return []
        
    # Sort chunks by timestamp
    sorted_chunks = sorted(chunks, key=lambda c: c.timestamp)
    
    merged = []
    current_chunk = None
    
    for chunk in sorted_chunks:
        if current_chunk is None:
            current_chunk = chunk
            continue
            
        # Check if chunks can be merged (same user, small gap)
        if (chunk.user_id == current_chunk.user_id and 
            chunk.sample_rate == current_chunk.sample_rate and
            chunk.channels == current_chunk.channels):
            
            # Calculate time gap
            current_end = current_chunk.timestamp.timestamp() + (current_chunk.duration_ms / 1000)
            chunk_start = chunk.timestamp.timestamp()
            gap_ms = (chunk_start - current_end) * 1000
            
            if gap_ms <= gap_threshold_ms:
                # Merge chunks
                merged_audio = current_chunk.audio_data + chunk.audio_data
                merged_duration = current_chunk.duration_ms + chunk.duration_ms + int(gap_ms)
                
                current_chunk = AudioChunk(
                    user_id=current_chunk.user_id,
                    user_name=current_chunk.user_name,
                    audio_data=merged_audio,
                    timestamp=current_chunk.timestamp,
                    duration_ms=merged_duration,
                    sample_rate=current_chunk.sample_rate,
                    channels=current_chunk.channels,
                    is_complete=chunk.is_complete,  # Use the latest chunk's completion status
                    silence_duration_ms=current_chunk.silence_duration_ms
                )
                continue
                
        # Cannot merge, add current chunk to results and start new one
        merged.append(current_chunk)
        current_chunk = chunk
        
    # Add the last chunk
    if current_chunk:
        merged.append(current_chunk)
        
    return merged


def filter_chunks_by_duration(chunks: list[AudioChunk], 
                             min_duration_ms: int = 250,
                             max_duration_ms: Optional[int] = None) -> list[AudioChunk]:
    """Filter chunks by duration criteria.
    
    Args:
        chunks: List of AudioChunk objects to filter
        min_duration_ms: Minimum duration to keep
        max_duration_ms: Maximum duration to keep (None for no limit)
        
    Returns:
        Filtered list of chunks
    """
    filtered = []
    
    for chunk in chunks:
        if chunk.duration_ms < min_duration_ms:
            continue
            
        if max_duration_ms and chunk.duration_ms > max_duration_ms:
            continue
            
        filtered.append(chunk)
        
    return filtered
