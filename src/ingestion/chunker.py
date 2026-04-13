"""
Text chunking strategies for optimal retrieval.
Implements multiple chunking approaches suitable for banking documents.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
import re

from src.config.settings import settings
from src.utils.logger import LoggerMixin


class ChunkingStrategy(Enum):
    """Available chunking strategies."""
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


@dataclass
class TextChunk:
    """
    Represents a chunk of text with metadata.
    """
    content: str
    metadata: Dict[str, Any]
    chunk_id: str
    start_char: int
    end_char: int
    
    def __post_init__(self) -> None:
        """Validate chunk after initialization."""
        if not self.content or not self.content.strip():
            raise ValueError("Chunk content cannot be empty")


class BaseChunker(LoggerMixin):
    """
    Base class for text chunking strategies.
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100
    ) -> None:
        """
        Initialize chunker.
        
        Args:
            chunk_size: Target size of chunks in characters
            chunk_overlap: Overlap between chunks in characters
            min_chunk_size: Minimum chunk size to keep
        """
        super().__init__()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[TextChunk]:
        """
        Chunk text into smaller pieces.
        Must be implemented by subclasses.
        
        Args:
            text: Input text to chunk
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of TextChunk objects
        """
        raise NotImplementedError("Subclasses must implement chunk_text")
    
    def _create_chunk(
        self,
        content: str,
        chunk_index: int,
        start_char: int,
        end_char: int,
        source_metadata: Optional[Dict[str, Any]] = None
    ) -> TextChunk:
        """
        Create a TextChunk object with metadata.
        
        Args:
            content: Chunk content
            chunk_index: Index of this chunk
            start_char: Start character position in original text
            end_char: End character position in original text
            source_metadata: Metadata from source document
            
        Returns:
            TextChunk object
        """
        metadata = source_metadata.copy() if source_metadata else {}
        metadata.update({
            "chunk_index": chunk_index,
            "chunk_size": len(content),
            "start_char": start_char,
            "end_char": end_char,
        })
        
        chunk_id = f"{metadata.get('source', 'unknown')}_{chunk_index}"
        
        return TextChunk(
            content=content,
            metadata=metadata,
            chunk_id=chunk_id,
            start_char=start_char,
            end_char=end_char
        )


class FixedSizeChunker(BaseChunker):
    """
    Simple fixed-size chunking with overlap.
    Fast but may split sentences awkwardly.
    """
    
    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[TextChunk]:
        """
        Chunk text into fixed-size pieces with overlap.
        
        Args:
            text: Input text
            metadata: Source metadata
            
        Returns:
            List of chunks
        """
        if not text or len(text) < self.min_chunk_size:
            return []
        
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk_content = text[start:end].strip()
            
            if len(chunk_content) >= self.min_chunk_size:
                chunk = self._create_chunk(
                    content=chunk_content,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                    source_metadata=metadata
                )
                chunks.append(chunk)
                chunk_index += 1
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            
            # Prevent infinite loop
            if start >= len(text):
                break
        
        self.log_operation(
            "chunk_text",
            status="completed",
            strategy="fixed",
            num_chunks=len(chunks)
        )
        
        return chunks


class RecursiveChunker(BaseChunker):
    """
    Recursive chunking that respects document structure.
    Splits on paragraphs, sentences, then words.
    Best for general-purpose use.
    """
    
    # Separators in order of preference
    SEPARATORS = [
        "\n\n",  # Paragraphs
        "\n",    # Lines
        ". ",    # Sentences
        "! ",
        "? ",
        "; ",
        ", ",    # Clauses
        " ",     # Words
    ]
    
    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[TextChunk]:
        """
        Recursively chunk text respecting natural boundaries.
        
        Args:
            text: Input text
            metadata: Source metadata
            
        Returns:
            List of chunks
        """
        if not text or len(text) < self.min_chunk_size:
            return []
        
        # Split text recursively
        splits = self._split_text_recursive(text, self.SEPARATORS)
        
        # Merge splits into chunks of appropriate size
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_index = 0
        char_position = 0
        
        for split in splits:
            split_size = len(split)
            
            # If adding this split exceeds chunk size, create a chunk
            if current_size + split_size > self.chunk_size and current_chunk:
                chunk_content = "".join(current_chunk).strip()
                
                if len(chunk_content) >= self.min_chunk_size:
                    chunk = self._create_chunk(
                        content=chunk_content,
                        chunk_index=chunk_index,
                        start_char=char_position - current_size,
                        end_char=char_position,
                        source_metadata=metadata
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                
                # Keep overlap
                overlap_size = 0
                overlap_chunks = []
                for i in range(len(current_chunk) - 1, -1, -1):
                    if overlap_size + len(current_chunk[i]) <= self.chunk_overlap:
                        overlap_chunks.insert(0, current_chunk[i])
                        overlap_size += len(current_chunk[i])
                    else:
                        break
                
                current_chunk = overlap_chunks
                current_size = overlap_size
            
            current_chunk.append(split)
            current_size += split_size
            char_position += split_size
        
        # Add remaining chunk
        if current_chunk:
            chunk_content = "".join(current_chunk).strip()
            if len(chunk_content) >= self.min_chunk_size:
                chunk = self._create_chunk(
                    content=chunk_content,
                    chunk_index=chunk_index,
                    start_char=char_position - current_size,
                    end_char=char_position,
                    source_metadata=metadata
                )
                chunks.append(chunk)
        
        self.log_operation(
            "chunk_text",
            status="completed",
            strategy="recursive",
            num_chunks=len(chunks)
        )
        
        return chunks
    
    def _split_text_recursive(
        self,
        text: str,
        separators: List[str]
    ) -> List[str]:
        """
        Recursively split text using separators.
        
        Args:
            text: Text to split
            separators: List of separators to try
            
        Returns:
            List of text splits
        """
        if not separators:
            return [text]
        
        separator = separators[0]
        remaining_separators = separators[1:]
        
        # Split by current separator
        splits = text.split(separator)
        
        # If we got good splits, return them
        if len(splits) > 1:
            result = []
            for i, split in enumerate(splits):
                if i < len(splits) - 1:
                    split += separator  # Add separator back
                if split:
                    result.append(split)
            return result
        
        # Otherwise, try next separator
        return self._split_text_recursive(text, remaining_separators)


class SemanticChunker(BaseChunker):
    """
    Semantic chunking based on topic/meaning boundaries.
    Uses sentence embeddings to detect topic shifts.
    More sophisticated but slower.
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100,
        similarity_threshold: float = 0.7
    ) -> None:
        """
        Initialize semantic chunker.
        
        Args:
            chunk_size: Target chunk size
            chunk_overlap: Overlap size
            min_chunk_size: Minimum chunk size
            similarity_threshold: Threshold for semantic similarity
        """
        super().__init__(chunk_size, chunk_overlap, min_chunk_size)
        self.similarity_threshold = similarity_threshold
    
    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[TextChunk]:
        """
        Chunk text based on semantic boundaries.
        
        Note: This is a simplified version. Full implementation would use
        sentence embeddings to detect topic shifts.
        
        Args:
            text: Input text
            metadata: Source metadata
            
        Returns:
            List of chunks
        """
        # For now, fall back to recursive chunking
        # Full implementation would:
        # 1. Split into sentences
        # 2. Generate embeddings for each sentence
        # 3. Calculate similarity between consecutive sentences
        # 4. Create chunks at similarity boundaries
        
        self.logger.warning(
            "Semantic chunking not fully implemented, using recursive chunking"
        )
        
        recursive_chunker = RecursiveChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            min_chunk_size=self.min_chunk_size
        )
        
        return recursive_chunker.chunk_text(text, metadata)


class ChunkerFactory:
    """
    Factory for creating chunker instances.
    """
    
    @staticmethod
    def create_chunker(
        strategy: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ) -> BaseChunker:
        """
        Create a chunker based on strategy.
        
        Args:
            strategy: Chunking strategy (fixed, recursive, semantic)
            chunk_size: Chunk size (uses settings default if None)
            chunk_overlap: Chunk overlap (uses settings default if None)
            
        Returns:
            Chunker instance
        """
        strategy = strategy or settings.chunking_strategy
        chunk_size = chunk_size or settings.chunk_size
        chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        if strategy == ChunkingStrategy.FIXED.value:
            return FixedSizeChunker(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        elif strategy == ChunkingStrategy.RECURSIVE.value:
            return RecursiveChunker(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        elif strategy == ChunkingStrategy.SEMANTIC.value:
            return SemanticChunker(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")

# Made with Bob
