"""
Hybrid retrieval combining dense (FAISS) and sparse (BM25) search.
Uses Reciprocal Rank Fusion (RRF) to merge results.
"""

from typing import List, Dict, Any, Optional
import numpy as np

from src.retrieval.vector_store import FAISSVectorStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.config.settings import settings
from src.utils.logger import LoggerMixin
from src.utils.monitoring import metrics


class HybridRetriever(LoggerMixin):
    """
    Combines dense and sparse retrieval for better results.
    
    Why Hybrid Search?
    - Dense (FAISS): Good for semantic similarity, understands meaning
    - Sparse (BM25): Good for exact keyword matching, handles rare terms
    - Together: Best of both worlds, more robust retrieval
    """
    
    def __init__(
        self,
        vector_store: FAISSVectorStore,
        bm25_retriever: BM25Retriever,
        dense_weight: Optional[float] = None,
        sparse_weight: Optional[float] = None,
        rrf_k: int = 60
    ) -> None:
        """
        Initialize hybrid retriever.
        
        Args:
            vector_store: FAISS vector store for dense retrieval
            bm25_retriever: BM25 retriever for sparse retrieval
            dense_weight: Weight for dense retrieval (uses settings default if None)
            sparse_weight: Weight for sparse retrieval (uses settings default if None)
            rrf_k: Constant for Reciprocal Rank Fusion (default: 60)
        """
        super().__init__()
        
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.dense_weight = dense_weight or settings.dense_weight
        self.sparse_weight = sparse_weight or settings.sparse_weight
        self.rrf_k = rrf_k
        
        # Validate weights
        if abs(self.dense_weight + self.sparse_weight - 1.0) > 0.01:
            raise ValueError(
                f"Weights must sum to 1.0, got {self.dense_weight + self.sparse_weight}"
            )
        
        self.log_operation(
            "init",
            status="completed",
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight
        )
    
    def search(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = 10,
        dense_top_k: Optional[int] = None,
        sparse_top_k: Optional[int] = None,
        fusion_method: str = "rrf"
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining dense and sparse retrieval.
        
        Args:
            query: Query text
            query_embedding: Query embedding for dense search
            top_k: Final number of results to return
            dense_top_k: Number of results from dense search (default: top_k * 2)
            sparse_top_k: Number of results from sparse search (default: top_k * 2)
            fusion_method: Method to fuse results (rrf, weighted)
            
        Returns:
            List of fused and ranked results
        """
        import time
        start_time = time.time()
        
        # Retrieve more candidates than needed for better fusion
        dense_top_k = dense_top_k or (top_k * 2)
        sparse_top_k = sparse_top_k or (top_k * 2)
        
        self.log_operation(
            "search",
            status="started",
            top_k=top_k,
            fusion_method=fusion_method
        )
        
        # Dense retrieval
        dense_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=dense_top_k,
            return_scores=True
        )
        
        # Sparse retrieval
        sparse_results = self.bm25_retriever.search(
            query=query,
            top_k=sparse_top_k,
            return_scores=True
        )
        
        # Fuse results
        if fusion_method == "rrf":
            fused_results = self._reciprocal_rank_fusion(
                dense_results,
                sparse_results,
                top_k
            )
        elif fusion_method == "weighted":
            fused_results = self._weighted_fusion(
                dense_results,
                sparse_results,
                top_k
            )
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        
        duration = time.time() - start_time
        
        # Record metrics
        metrics.record_retrieval(
            retrieval_type="hybrid",
            duration=duration,
            num_documents=len(fused_results)
        )
        
        self.log_operation(
            "search",
            status="completed",
            dense_results=len(dense_results),
            sparse_results=len(sparse_results),
            fused_results=len(fused_results),
            duration=duration
        )
        
        return fused_results
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        Fuse results using Reciprocal Rank Fusion (RRF).
        
        RRF Formula: score = sum(1 / (k + rank))
        where k is a constant (typically 60) and rank is the position in the list.
        
        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse retrieval
            top_k: Number of results to return
            
        Returns:
            Fused and ranked results
        """
        # Create a dictionary to accumulate RRF scores
        rrf_scores: Dict[str, float] = {}
        result_map: Dict[str, Dict[str, Any]] = {}
        
        # Process dense results
        for rank, result in enumerate(dense_results, 1):
            chunk_id = result["metadata"].get("chunk_id", f"chunk_{result['index']}")
            rrf_score = self.dense_weight / (self.rrf_k + rank)
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + rrf_score
            
            if chunk_id not in result_map:
                result_map[chunk_id] = result.copy()
                result_map[chunk_id]["dense_rank"] = rank
                result_map[chunk_id]["dense_score"] = result.get("score", 0)
        
        # Process sparse results
        for rank, result in enumerate(sparse_results, 1):
            chunk_id = result["metadata"].get("chunk_id", f"chunk_{result['index']}")
            rrf_score = self.sparse_weight / (self.rrf_k + rank)
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + rrf_score
            
            if chunk_id not in result_map:
                result_map[chunk_id] = result.copy()
            
            result_map[chunk_id]["sparse_rank"] = rank
            result_map[chunk_id]["sparse_score"] = result.get("score", 0)
        
        # Sort by RRF score
        sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Build final results
        fused_results = []
        for chunk_id, rrf_score in sorted_ids[:top_k]:
            result = result_map[chunk_id]
            result["hybrid_score"] = rrf_score
            result["fusion_method"] = "rrf"
            fused_results.append(result)
        
        return fused_results
    
    def _weighted_fusion(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        Fuse results using weighted score combination.
        
        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse retrieval
            top_k: Number of results to return
            
        Returns:
            Fused and ranked results
        """
        # Normalize scores to [0, 1] range
        def normalize_scores(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if not results:
                return results
            
            scores = [r.get("score", 0) for r in results]
            min_score = min(scores)
            max_score = max(scores)
            
            if max_score - min_score < 1e-6:
                # All scores are the same
                for r in results:
                    r["normalized_score"] = 1.0
            else:
                for r in results:
                    r["normalized_score"] = (r.get("score", 0) - min_score) / (max_score - min_score)
            
            return results
        
        dense_results = normalize_scores(dense_results)
        sparse_results = normalize_scores(sparse_results)
        
        # Combine scores
        combined_scores: Dict[str, float] = {}
        result_map: Dict[str, Dict[str, Any]] = {}
        
        # Process dense results
        for result in dense_results:
            chunk_id = result["metadata"].get("chunk_id", f"chunk_{result['index']}")
            score = result.get("normalized_score", 0) * self.dense_weight
            combined_scores[chunk_id] = combined_scores.get(chunk_id, 0) + score
            
            if chunk_id not in result_map:
                result_map[chunk_id] = result.copy()
                result_map[chunk_id]["dense_score"] = result.get("score", 0)
        
        # Process sparse results
        for result in sparse_results:
            chunk_id = result["metadata"].get("chunk_id", f"chunk_{result['index']}")
            score = result.get("normalized_score", 0) * self.sparse_weight
            combined_scores[chunk_id] = combined_scores.get(chunk_id, 0) + score
            
            if chunk_id not in result_map:
                result_map[chunk_id] = result.copy()
            
            result_map[chunk_id]["sparse_score"] = result.get("score", 0)
        
        # Sort by combined score
        sorted_ids = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Build final results
        fused_results = []
        for chunk_id, combined_score in sorted_ids[:top_k]:
            result = result_map[chunk_id]
            result["hybrid_score"] = combined_score
            result["fusion_method"] = "weighted"
            fused_results.append(result)
        
        return fused_results
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the hybrid retriever.
        
        Returns:
            Dictionary of statistics
        """
        return {
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "rrf_k": self.rrf_k,
            "vector_store_size": self.vector_store.size(),
            "bm25_index_size": self.bm25_retriever.size(),
            "vector_store_stats": self.vector_store.get_statistics(),
            "bm25_stats": self.bm25_retriever.get_statistics()
        }

# Made with Bob
