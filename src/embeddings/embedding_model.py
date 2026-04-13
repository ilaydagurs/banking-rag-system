"""
Embedding model wrapper for generating text embeddings.
Uses sentence-transformers for multilingual support.
"""

from typing import List, Union, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from src.config.settings import settings
from src.utils.logger import LoggerMixin
from src.utils.monitoring import metrics


class EmbeddingModel(LoggerMixin):
    """
    Wrapper for sentence-transformer embedding models.
    Handles model loading, caching, and batch processing.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        normalize_embeddings: bool = True
    ) -> None:
        """
        Initialize embedding model.
        
        Args:
            model_name: Name of the sentence-transformer model
            device: Device to use (cuda, cpu, mps). Auto-detected if None
            normalize_embeddings: Whether to normalize embeddings to unit length
        """
        super().__init__()
        
        self.model_name = model_name or settings.embedding_model
        self.normalize_embeddings = normalize_embeddings
        
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        self.model: Optional[SentenceTransformer] = None
        
        self.log_operation(
            "init",
            status="completed",
            model_name=self.model_name,
            device=self.device
        )
    
    def load_model(self) -> None:
        """
        Load the embedding model.
        Lazy loading to avoid loading model if not needed.
        """
        if self.model is not None:
            return
        
        self.log_operation("load_model", status="started", model=self.model_name)
        
        try:
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
            
            # Set to evaluation mode
            self.model.eval()
            
            self.log_operation(
                "load_model",
                status="completed",
                model=self.model_name,
                embedding_dim=self.get_embedding_dimension()
            )
            
        except Exception as e:
            self.log_error(e, "load_model", model=self.model_name)
            raise
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for processing (uses settings default if None)
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        # Ensure model is loaded
        if self.model is None:
            self.load_model()
        
        # Convert single text to list
        is_single = isinstance(texts, str)
        if is_single:
            texts = [texts]
        
        batch_size = batch_size or settings.embedding_batch_size
        
        self.log_operation(
            "encode",
            status="started",
            num_texts=len(texts),
            batch_size=batch_size
        )
        
        try:
            import time
            start_time = time.time()
            
            # Generate embeddings
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True
            )
            
            duration = time.time() - start_time
            
            # Record metrics
            metrics.record_embedding(duration)
            
            self.log_operation(
                "encode",
                status="completed",
                num_texts=len(texts),
                duration=duration,
                embeddings_shape=embeddings.shape
            )
            
            # Return single embedding if input was single text
            if is_single:
                return embeddings[0]
            
            return embeddings
            
        except Exception as e:
            self.log_error(e, "encode", num_texts=len(texts))
            raise
    
    def encode_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate embeddings for a batch of texts.
        Alias for encode() for clarity.
        
        Args:
            texts: List of texts
            batch_size: Batch size for processing
            
        Returns:
            Numpy array of embeddings
        """
        return self.encode(texts, batch_size=batch_size)
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this model.
        
        Returns:
            Embedding dimension
        """
        if self.model is None:
            self.load_model()
        
        return self.model.get_sentence_embedding_dimension()
    
    def similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Cosine similarity score
        """
        # Normalize if not already normalized
        if not self.normalize_embeddings:
            embedding1 = embedding1 / np.linalg.norm(embedding1)
            embedding2 = embedding2 / np.linalg.norm(embedding2)
        
        return float(np.dot(embedding1, embedding2))
    
    def batch_similarity(
        self,
        query_embedding: np.ndarray,
        document_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Calculate cosine similarity between query and multiple documents.
        
        Args:
            query_embedding: Query embedding (1D array)
            document_embeddings: Document embeddings (2D array)
            
        Returns:
            Array of similarity scores
        """
        # Normalize if not already normalized
        if not self.normalize_embeddings:
            query_embedding = query_embedding / np.linalg.norm(query_embedding)
            document_embeddings = document_embeddings / np.linalg.norm(
                document_embeddings,
                axis=1,
                keepdims=True
            )
        
        # Compute dot product (cosine similarity for normalized vectors)
        similarities = np.dot(document_embeddings, query_embedding)
        
        return similarities
    
    def __del__(self) -> None:
        """Cleanup when object is destroyed."""
        if self.model is not None:
            del self.model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class EmbeddingCache:
    """
    Simple in-memory cache for embeddings.
    Useful for avoiding recomputation of frequently used embeddings.
    """
    
    def __init__(self, max_size: int = 10000) -> None:
        """
        Initialize embedding cache.
        
        Args:
            max_size: Maximum number of embeddings to cache
        """
        self.cache: dict[str, np.ndarray] = {}
        self.max_size = max_size
        self.access_count: dict[str, int] = {}
    
    def get(self, text: str) -> Optional[np.ndarray]:
        """
        Get embedding from cache.
        
        Args:
            text: Text to look up
            
        Returns:
            Cached embedding or None if not found
        """
        if text in self.cache:
            self.access_count[text] = self.access_count.get(text, 0) + 1
            return self.cache[text]
        return None
    
    def put(self, text: str, embedding: np.ndarray) -> None:
        """
        Store embedding in cache.
        
        Args:
            text: Text key
            embedding: Embedding to cache
        """
        # If cache is full, remove least accessed item
        if len(self.cache) >= self.max_size:
            least_accessed = min(self.access_count.items(), key=lambda x: x[1])[0]
            del self.cache[least_accessed]
            del self.access_count[least_accessed]
        
        self.cache[text] = embedding
        self.access_count[text] = 0
    
    def clear(self) -> None:
        """Clear the cache."""
        self.cache.clear()
        self.access_count.clear()
    
    def size(self) -> int:
        """Get current cache size."""
        return len(self.cache)


class CachedEmbeddingModel(EmbeddingModel):
    """
    Embedding model with caching support.
    Useful for development and testing.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
        cache_size: int = 10000
    ) -> None:
        """
        Initialize cached embedding model.
        
        Args:
            model_name: Name of the sentence-transformer model
            device: Device to use
            normalize_embeddings: Whether to normalize embeddings
            cache_size: Maximum cache size
        """
        super().__init__(model_name, device, normalize_embeddings)
        self.cache = EmbeddingCache(max_size=cache_size)
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Generate embeddings with caching.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        is_single = isinstance(texts, str)
        if is_single:
            texts = [texts]
        
        # Check cache for each text
        embeddings = []
        texts_to_encode = []
        indices_to_encode = []
        
        for i, text in enumerate(texts):
            cached = self.cache.get(text)
            if cached is not None:
                embeddings.append(cached)
                metrics.record_cache_hit()
            else:
                embeddings.append(None)
                texts_to_encode.append(text)
                indices_to_encode.append(i)
                metrics.record_cache_miss()
        
        # Encode uncached texts
        if texts_to_encode:
            new_embeddings = super().encode(
                texts_to_encode,
                batch_size=batch_size,
                show_progress=show_progress
            )
            
            # Store in cache and update results
            for i, (text, embedding) in enumerate(zip(texts_to_encode, new_embeddings)):
                self.cache.put(text, embedding)
                embeddings[indices_to_encode[i]] = embedding
        
        result = np.array(embeddings)
        
        if is_single:
            return result[0]
        
        return result

# Made with Bob
