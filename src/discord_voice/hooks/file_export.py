"""File export hook implementation."""

import asyncio
import logging
from pathlib import Path
from typing import Optional

import aiofiles

from .base import BaseHook
from ..audio import save_audio_chunk
from ..types import AudioChunk


logger = logging.getLogger(__name__)


class FileExportHook(BaseHook):
    """Hook for exporting audio chunks to files.
    
    Automatically saves audio chunks as WAV files with metadata
    in the filename for easy identification.
    """
    
    def __init__(self, 
                 export_directory: str = "./audio_exports",
                 filename_template: str = "{timestamp}_{user_name}_{duration_ms}ms",
                 create_user_folders: bool = True,
                 export_complete_only: bool = True):
        """Initialize the file export hook.
        
        Args:
            export_directory: Directory to save audio files
            filename_template: Template for generating filenames
            create_user_folders: Whether to create separate folders per user
            export_complete_only: Only export complete utterances
        """
        super().__init__("FileExportHook")
        
        self.export_directory = Path(export_directory)
        self.filename_template = filename_template
        self.create_user_folders = create_user_folders
        self.export_complete_only = export_complete_only
        
        # Statistics
        self._files_exported = 0
        self._total_duration_ms = 0
        self._export_errors = 0
        
    async def on_chunk_ready(self, chunk: AudioChunk) -> None:
        """Export audio chunk to file.
        
        Args:
            chunk: Audio chunk to export
        """
        if not self.is_enabled:
            return
            
        # Skip incomplete chunks if configured
        if self.export_complete_only and not chunk.is_complete:
            logger.debug(f"Skipping incomplete chunk for user {chunk.user_name}")
            return
            
        try:
            await self._export_chunk(chunk)
            
        except Exception as e:
            self._export_errors += 1
            logger.error(f"Failed to export audio chunk for {chunk.user_name}: {e}")
            
    async def _export_chunk(self, chunk: AudioChunk) -> None:
        """Export a single audio chunk.
        
        Args:
            chunk: Audio chunk to export
        """
        # Determine output directory
        if self.create_user_folders:
            # Sanitize username for filesystem
            safe_username = self._sanitize_filename(chunk.user_name)
            output_dir = self.export_directory / safe_username
        else:
            output_dir = self.export_directory
            
        # Create directory if it doesn't exist
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        filename = self._generate_filename(chunk)
        filepath = output_dir / f"{filename}.wav"
        
        # Avoid overwriting existing files
        if filepath.exists():
            counter = 1
            while filepath.exists():
                filepath = output_dir / f"{filename}_{counter}.wav"
                counter += 1
                
        # Export audio chunk
        await save_audio_chunk(chunk, str(filepath))
        
        # Update statistics
        self._files_exported += 1
        self._total_duration_ms += chunk.duration_ms
        
        logger.info(
            f"Exported audio chunk: {filepath.name} "
            f"({chunk.duration_ms}ms, {chunk.user_name})"
        )
        
        # Write metadata file
        if self.create_user_folders:
            await self._write_metadata(chunk, filepath)
            
    def _generate_filename(self, chunk: AudioChunk) -> str:
        """Generate filename for audio chunk.
        
        Args:
            chunk: Audio chunk
            
        Returns:
            Generated filename (without extension)
        """
        try:
            # Format timestamp
            timestamp_str = chunk.timestamp.strftime("%Y%m%d_%H%M%S")
            
            # Sanitize username
            safe_username = self._sanitize_filename(chunk.user_name)
            
            # Format filename using template
            filename = self.filename_template.format(
                timestamp=timestamp_str,
                user_name=safe_username,
                user_id=chunk.user_id,
                duration_ms=chunk.duration_ms,
                sample_rate=chunk.sample_rate,
                channels=chunk.channels,
                is_complete="complete" if chunk.is_complete else "partial"
            )
            
            return self._sanitize_filename(filename)
            
        except Exception as e:
            logger.error(f"Error generating filename: {e}")
            # Fallback to simple format
            return f"{chunk.timestamp.strftime('%Y%m%d_%H%M%S')}_{chunk.user_id}"
            
    def _sanitize_filename(self, filename: str) -> str:
        """Sanitize filename for filesystem compatibility.
        
        Args:
            filename: Original filename
            
        Returns:
            Sanitized filename
        """
        # Replace problematic characters
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            filename = filename.replace(char, '_')
            
        # Remove multiple underscores
        while '__' in filename:
            filename = filename.replace('__', '_')
            
        # Trim and limit length
        filename = filename.strip('_. ').replace(' ', '_')
        
        # Limit filename length (Windows has 255 char limit)
        if len(filename) > 200:
            filename = filename[:200]
            
        return filename
        
    async def _write_metadata(self, chunk: AudioChunk, filepath: Path) -> None:
        """Write metadata file alongside audio file.
        
        Args:
            chunk: Audio chunk
            filepath: Path to audio file
        """
        try:
            metadata_path = filepath.with_suffix('.txt')
            
            metadata_content = [
                f"Audio Chunk Metadata",
                f"=====================",
                f"User ID: {chunk.user_id}",
                f"Username: {chunk.user_name}",
                f"Timestamp: {chunk.timestamp.isoformat()}",
                f"Duration: {chunk.duration_ms}ms",
                f"Sample Rate: {chunk.sample_rate}Hz",
                f"Channels: {chunk.channels}",
                f"Complete Utterance: {chunk.is_complete}",
                f"Silence Before: {chunk.silence_duration_ms}ms",
                f"Audio File: {filepath.name}",
                f"File Size: {len(chunk.audio_data)} bytes"
            ]
            
            async with aiofiles.open(metadata_path, 'w', encoding='utf-8') as f:
                await f.write('\n'.join(metadata_content))
                
        except Exception as e:
            logger.error(f"Failed to write metadata file: {e}")
            
    async def on_speaking_start(self, user_id: int, user_name: str) -> None:
        """Handle speaking start event.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        if self.is_enabled:
            logger.debug(f"User {user_name} started speaking")
            
    async def on_speaking_stop(self, user_id: int, user_name: str) -> None:
        """Handle speaking stop event.
        
        Args:
            user_id: Discord user ID
            user_name: Discord username
        """
        if self.is_enabled:
            logger.debug(f"User {user_name} stopped speaking")
            
    def get_statistics(self) -> dict:
        """Get export statistics.
        
        Returns:
            Dictionary with export statistics
        """
        return {
            "files_exported": self._files_exported,
            "total_duration_ms": self._total_duration_ms,
            "total_duration_minutes": self._total_duration_ms / 60000,
            "export_errors": self._export_errors,
            "export_directory": str(self.export_directory),
            "create_user_folders": self.create_user_folders,
            "export_complete_only": self.export_complete_only
        }
        
    def set_export_directory(self, directory: str) -> None:
        """Change the export directory.
        
        Args:
            directory: New export directory path
        """
        self.export_directory = Path(directory)
        logger.info(f"Export directory changed to: {self.export_directory}")
        
    def set_filename_template(self, template: str) -> None:
        """Change the filename template.
        
        Args:
            template: New filename template
        """
        self.filename_template = template
        logger.info(f"Filename template changed to: {template}")
        
    async def cleanup(self) -> None:
        """Cleanup hook resources."""
        try:
            stats = self.get_statistics()
            logger.info(
                f"FileExportHook cleanup - Exported {stats['files_exported']} files, "
                f"{stats['total_duration_minutes']:.1f} minutes total"
            )
            
        except Exception as e:
            logger.error(f"Error during FileExportHook cleanup: {e}")
            
    def __str__(self) -> str:
        """String representation."""
        return (
            f"FileExportHook(dir={self.export_directory}, "
            f"exported={self._files_exported}, enabled={self.is_enabled})"
        )
