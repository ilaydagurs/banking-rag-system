"""
Batch processing utilities for efficient embedding generation.
Handles large-scale document processing with progress tracking.
"""

from typing import List, Dict, Any, Optional, Callable
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np

from src.embeddings.embedding_model import EmbeddingModel
from src.ingestion.chunker import TextChunk
from src.utils.logger import LoggerMixin


class BatchEmbeddingProcessor(LoggerMixin):
    """
    Process large batches of text chunks and generate embeddings.
    Includes progress tracking, error handling, and result persistence.
    """
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        batch_size: int = 32,
        save_intermediate: bool = True,
        output_dir: Optional[str] = None
    ) -> None:
        """
        Initialize batch processor.
        
        Args:
            embedding_model: Embedding model instance
            batch_size: Number of texts to process at once
            save_intermediate: Save results after each batch
            output_dir: Directory to save intermediate results
        """
        super().__init__()
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.save_intermediate = save_intermediate
        self.output_dir = Path(output_dir) if output_dir else None
        
        if self.save_intermediate and self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def process_chunks(
        self,
        chunks: List[TextChunk],
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Process text chunks and generate embeddings.
        
        Args:
            chunks: List of TextChunk objects
            show_progress: Show progress bar
            
        Returns:
            List of dictionaries with chunk data and embeddings
        """
        self.log_operation(
            "process_chunks",
            status="started",
            num_chunks=len(chunks),
            batch_size=self.batch_size
        )
        
        results = []
        failed_chunks = []
        
        # Process in batches
        iterator = range(0, len(chunks), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Processing chunks")
        
        for i in iterator:
            batch = chunks[i:i + self.batch_size]
            
            try:
                batch_results = self._process_batch(batch)
                results.extend(batch_results)
                
                # Save intermediate results
                if self.save_intermediate and self.output_dir:
                    self._save_batch(batch_results, i // self.batch_size)
                
            except Exception as e:
                self.log_error(
                    e,
                    "process_batch",
                    batch_start=i,
                    batch_size=len(batch)
                )
                failed_chunks.extend(batch)
        
        self.log_operation(
            "process_chunks",
            status="completed",
            total_chunks=len(chunks),
            successful=len(results),
            failed=len(failed_chunks)
        )
        
        if failed_chunks:
            self.logger.warning(
                f"Failed to process {len(failed_chunks)} chunks",
                failed_chunk_ids=[c.chunk_id for c in failed_chunks]
            )
        
        return results
    
    def _process_batch(
        self,
        batch: List[TextChunk]
    ) -> List[Dict[str, Any]]:
        """
        Process a single batch of chunks.
        
        Args:
            batch: List of TextChunk objects
            
        Returns:
            List of processed results
        """
        # Extract text content
        texts = [chunk.content for chunk in batch]
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(texts, batch_size=len(texts))
        
        # Combine chunks with embeddings
        results = []
        for chunk, embedding in zip(batch, embeddings):
            result = {
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "metadata": chunk.metadata,
                "embedding": embedding.tolist(),  # Convert to list for JSON serialization
                "start_char": chunk.start_char,
                "end_char": chunk.end_char
            }
            results.append(result)
        
        return results
    
    def _save_batch(
        self,
        batch_results: List[Dict[str, Any]],
        batch_index: int
    ) -> None:
        """
        Save batch results to disk.
        
        Args:
            batch_results: Results to save
            batch_index: Index of this batch
        """
        if not self.output_dir:
            return
        
        output_file = self.output_dir / f"batch_{batch_index:04d}.json"
        
        try:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(batch_results, f, ensure_ascii=False, indent=2)
            
            self.logger.debug(f"Saved batch {batch_index} to {output_file}")
            
        except Exception as e:
            self.log_error(e, "save_batch", batch_index=batch_index)
    
    def load_processed_results(self) -> List[Dict[str, Any]]:
        """
        Load all processed results from disk.
        
        Returns:
            List of all processed chunks with embeddings
        """
        if not self.output_dir or not self.output_dir.exists():
            return []
        
        results = []
        batch_files = sorted(self.output_dir.glob("batch_*.json"))
        
        for batch_file in batch_files:
            try:
                with open(batch_file, "r", encoding="utf-8") as f:
                    batch_results = json.load(f)
                    results.extend(batch_results)
            except Exception as e:
                self.log_error(e, "load_batch", file=str(batch_file))
        
        self.logger.info(f"Loaded {len(results)} processed chunks from disk")
        
        return results
    
    def process_with_callback(
        self,
        chunks: List[TextChunk],
        callback: Callable[[List[Dict[str, Any]]], None],
        show_progress: bool = True
    ) -> None:
        """
        Process chunks and call callback function after each batch.
        Useful for streaming results to a database or vector store.
        
        Args:
            chunks: List of TextChunk objects
            callback: Function to call with each batch of results
            show_progress: Show progress bar
        """
        self.log_operation(
            "process_with_callback",
            status="started",
            num_chunks=len(chunks)
        )
        
        iterator = range(0, len(chunks), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Processing chunks")
        
        for i in iterator:
            batch = chunks[i:i + self.batch_size]
            
            try:
                batch_results = self._process_batch(batch)
                callback(batch_results)
                
            except Exception as e:
                self.log_error(
                    e,
                    "process_with_callback",
                    batch_start=i
                )
        
        self.log_operation(
            "process_with_callback",
            status="completed"
        )


class EmbeddingAggregator:
    """
    Aggregate embeddings for analysis and quality checks.
    """
    
    @staticmethod
    def compute_statistics(embeddings: np.ndarray) -> Dict[str, Any]:
        """
        Compute statistics about embeddings.
        
        Args:
            embeddings: Array of embeddings
            
        Returns:
            Dictionary of statistics
        """
        return {
            "count": len(embeddings),
            "dimension": embeddings.shape[1] if len(embeddings.shape) > 1 else embeddings.shape[0],
            "mean_norm": float(np.mean(np.linalg.norm(embeddings, axis=1))),
            "std_norm": float(np.std(np.linalg.norm(embeddings, axis=1))),
            "min_norm": float(np.min(np.linalg.norm(embeddings, axis=1))),
            "max_norm": float(np.max(np.linalg.norm(embeddings, axis=1))),
        }
    
    @staticmethod
    def find_similar_chunks(
        query_embedding: np.ndarray,
        chunk_embeddings: np.ndarray,
        top_k: int = 10
    ) -> List[int]:
        """
        Find most similar chunks to a query.
        
        Args:
            query_embedding: Query embedding
            chunk_embeddings: Array of chunk embeddings
            top_k: Number of results to return
            
        Returns:
            List of indices of most similar chunks
        """
        # Compute cosine similarity
        similarities = np.dot(chunk_embeddings, query_embedding)
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        return top_indices.tolist()
    
    @staticmethod
    def detect_duplicates(
        embeddings: np.ndarray,
        threshold: float = 0.95
    ) -> List[tuple[int, int]]:
        """
        Detect near-duplicate chunks based on embedding similarity.
        
        Args:
            embeddings: Array of embeddings
            threshold: Similarity threshold for duplicates
            
        Returns:
            List of (index1, index2) pairs of duplicates
        """
        duplicates = []
        
        # Compute pairwise similarities
        similarities = np.dot(embeddings, embeddings.T)
        
        # Find pairs above threshold (excluding diagonal)
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                if similarities[i, j] >= threshold:
                    duplicates.append((i, j))
        
        return duplicates

# Made with Bob
