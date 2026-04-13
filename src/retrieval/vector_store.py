"""
Vector store implementation using FAISS.
Handles efficient similarity search over document embeddings.
"""

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json
import pickle
import numpy as np
import faiss

from src.config.settings import settings
from src.utils.logger import LoggerMixin
from src.utils.monitoring import metrics


class FAISSVectorStore(LoggerMixin):
    """
    FAISS-based vector store for efficient similarity search.
    Supports multiple index types and persistence.
    """
    
    def __init__(
        self,
        dimension: int,
        index_type: str = "flat",
        metric: str = "cosine"
    ) -> None:
        """
        Initialize FAISS vector store.
        
        Args:
            dimension: Dimension of embeddings
            index_type: Type of FAISS index (flat, ivf, hnsw)
            metric: Distance metric (cosine, l2, ip)
        """
        super().__init__()
        
        self.dimension = dimension
        self.index_type = index_type
        self.metric = metric
        
        # Initialize index
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, Any]] = []
        self.id_to_index: Dict[str, int] = {}
        
        self._create_index()
        
        self.log_operation(
            "init",
            status="completed",
            dimension=dimension,
            index_type=index_type,
            metric=metric
        )
    
    def _create_index(self) -> None:
        """Create FAISS index based on configuration."""
        if self.index_type == "flat":
            # Flat index: exact search, no training needed
            if self.metric == "cosine":
                # For cosine similarity, use inner product with normalized vectors
                self.index = faiss.IndexFlatIP(self.dimension)
            elif self.metric == "l2":
                self.index = faiss.IndexFlatL2(self.dimension)
            else:
                raise ValueError(f"Unsupported metric: {self.metric}")
        
        elif self.index_type == "ivf":
            # IVF index: faster search with some accuracy trade-off
            # Requires training
            nlist = 100  # Number of clusters
            quantizer = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
        
        elif self.index_type == "hnsw":
            # HNSW index: hierarchical navigable small world
            # Fast and accurate, no training needed
            M = 32  # Number of connections per layer
            self.index = faiss.IndexHNSWFlat(self.dimension, M)
        
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
        
        self.logger.info(f"Created FAISS index: {self.index_type}")
    
    def add(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]],
        ids: Optional[List[str]] = None
    ) -> None:
        """
        Add embeddings to the vector store.
        
        Args:
            embeddings: Array of embeddings (n_samples, dimension)
            metadata: List of metadata dictionaries
            ids: Optional list of IDs for the embeddings
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        if self.index is None:
            raise RuntimeError("Index not initialized")
        
        self.log_operation(
            "add",
            status="started",
            num_embeddings=len(embeddings)
        )
        
        # Normalize embeddings for cosine similarity
        if self.metric == "cosine":
            faiss.normalize_L2(embeddings)
        
        # Train index if needed (IVF)
        if self.index_type == "ivf" and not self.index.is_trained:
            self.logger.info("Training IVF index...")
            self.index.train(embeddings)
        
        # Get current size before adding
        start_idx = self.index.ntotal
        
        # Add to index
        self.index.add(embeddings)
        
        # Store metadata and IDs
        for i, meta in enumerate(metadata):
            idx = start_idx + i
            self.metadata.append(meta)
            
            # Store ID mapping
            if ids:
                chunk_id = ids[i]
            else:
                chunk_id = meta.get("chunk_id", f"chunk_{idx}")
            
            self.id_to_index[chunk_id] = idx
        
        # Update metrics
        metrics.update_vector_store_size(self.index.ntotal)
        
        self.log_operation(
            "add",
            status="completed",
            num_embeddings=len(embeddings),
            total_vectors=self.index.ntotal
        )
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        return_scores: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors.
        
        Args:
            query_embedding: Query embedding (1D array)
            top_k: Number of results to return
            return_scores: Whether to include similarity scores
            
        Returns:
            List of results with metadata and optional scores
        """
        if self.index is None or self.index.ntotal == 0:
            self.logger.warning("Vector store is empty")
            return []
        
        import time
        start_time = time.time()
        
        # Ensure query is 2D
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Normalize for cosine similarity
        if self.metric == "cosine":
            faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, top_k)
        
        # Flatten results (we only have one query)
        scores = scores[0]
        indices = indices[0]
        
        # Build results
        results = []
        for score, idx in zip(scores, indices):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
            
            result = {
                "content": self.metadata[idx].get("content", ""),
                "metadata": self.metadata[idx],
                "index": int(idx)
            }
            
            if return_scores:
                # Convert distance to similarity score
                if self.metric == "cosine":
                    result["score"] = float(score)  # Already similarity for IP
                elif self.metric == "l2":
                    result["score"] = float(1.0 / (1.0 + score))  # Convert distance to similarity
                else:
                    result["score"] = float(score)
            
            results.append(result)
        
        duration = time.time() - start_time
        
        # Record metrics
        metrics.record_retrieval(
            retrieval_type="dense",
            duration=duration,
            num_documents=len(results)
        )
        
        self.log_operation(
            "search",
            status="completed",
            top_k=top_k,
            results_found=len(results),
            duration=duration
        )
        
        return results
    
    def batch_search(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10
    ) -> List[List[Dict[str, Any]]]:
        """
        Search for multiple queries at once.
        
        Args:
            query_embeddings: Array of query embeddings (n_queries, dimension)
            top_k: Number of results per query
            
        Returns:
            List of result lists, one per query
        """
        if self.index is None or self.index.ntotal == 0:
            return [[] for _ in range(len(query_embeddings))]
        
        # Normalize for cosine similarity
        if self.metric == "cosine":
            faiss.normalize_L2(query_embeddings)
        
        # Search
        scores, indices = self.index.search(query_embeddings, top_k)
        
        # Build results for each query
        all_results = []
        for query_scores, query_indices in zip(scores, indices):
            results = []
            for score, idx in zip(query_scores, query_indices):
                if idx == -1:
                    continue
                
                result = {
                    "content": self.metadata[idx].get("content", ""),
                    "metadata": self.metadata[idx],
                    "score": float(score),
                    "index": int(idx)
                }
                results.append(result)
            
            all_results.append(results)
        
        return all_results
    
    def get_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a chunk by its ID.
        
        Args:
            chunk_id: Chunk ID
            
        Returns:
            Chunk data or None if not found
        """
        idx = self.id_to_index.get(chunk_id)
        if idx is None:
            return None
        
        return {
            "content": self.metadata[idx].get("content", ""),
            "metadata": self.metadata[idx],
            "index": idx
        }
    
    def save(self, index_path: Optional[str] = None, metadata_path: Optional[str] = None) -> None:
        """
        Save index and metadata to disk.
        
        Args:
            index_path: Path to save FAISS index
            metadata_path: Path to save metadata
        """
        index_path = index_path or settings.faiss_index_path
        metadata_path = metadata_path or settings.metadata_path
        
        # Create directories
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
        
        self.log_operation("save", status="started", index_path=index_path)
        
        try:
            # Save FAISS index
            faiss.write_index(self.index, index_path)
            
            # Save metadata
            metadata_dict = {
                "metadata": self.metadata,
                "id_to_index": self.id_to_index,
                "dimension": self.dimension,
                "index_type": self.index_type,
                "metric": self.metric,
                "total_vectors": self.index.ntotal
            }
            
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata_dict, f, ensure_ascii=False, indent=2)
            
            self.log_operation(
                "save",
                status="completed",
                index_path=index_path,
                metadata_path=metadata_path,
                total_vectors=self.index.ntotal
            )
            
        except Exception as e:
            self.log_error(e, "save", index_path=index_path)
            raise
    
    def load(self, index_path: Optional[str] = None, metadata_path: Optional[str] = None) -> None:
        """
        Load index and metadata from disk.
        
        Args:
            index_path: Path to FAISS index
            metadata_path: Path to metadata
        """
        index_path = index_path or settings.faiss_index_path
        metadata_path = metadata_path or settings.metadata_path
        
        self.log_operation("load", status="started", index_path=index_path)
        
        try:
            # Load FAISS index
            self.index = faiss.read_index(index_path)
            
            # Load metadata
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata_dict = json.load(f)
            
            self.metadata = metadata_dict["metadata"]
            self.id_to_index = metadata_dict["id_to_index"]
            self.dimension = metadata_dict["dimension"]
            self.index_type = metadata_dict["index_type"]
            self.metric = metadata_dict["metric"]
            
            # Update metrics
            metrics.update_vector_store_size(self.index.ntotal)
            
            self.log_operation(
                "load",
                status="completed",
                index_path=index_path,
                total_vectors=self.index.ntotal
            )
            
        except Exception as e:
            self.log_error(e, "load", index_path=index_path)
            raise
    
    def clear(self) -> None:
        """Clear the vector store."""
        self._create_index()
        self.metadata = []
        self.id_to_index = {}
        metrics.update_vector_store_size(0)
        self.logger.info("Vector store cleared")
    
    def size(self) -> int:
        """Get the number of vectors in the store."""
        return self.index.ntotal if self.index else 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary of statistics
        """
        return {
            "total_vectors": self.size(),
            "dimension": self.dimension,
            "index_type": self.index_type,
            "metric": self.metric,
            "is_trained": self.index.is_trained if hasattr(self.index, "is_trained") else True
        }

# Made with Bob
