"""
Re-ranking module using cross-encoder models.
Improves retrieval quality by re-scoring candidate documents.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sentence_transformers import CrossEncoder

from src.config.settings import settings
from src.utils.logger import LoggerMixin


class Reranker(LoggerMixin):
    """
    Re-ranks retrieved documents using a cross-encoder model.
    
    Why Re-ranking?
    - Initial retrieval (bi-encoder) is fast but less accurate
    - Re-ranking (cross-encoder) is slower but more accurate
    - Strategy: Retrieve many candidates quickly, then re-rank top results
    - Typical improvement: 20-30% better relevance in top results
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None
    ) -> None:
        """
        Initialize re-ranker.
        
        Args:
            model_name: Name of the cross-encoder model
            device: Device to use (cuda, cpu, mps)
        """
        super().__init__()
        
        self.model_name = model_name or settings.reranker_model
        
        # Auto-detect device
        if device is None:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        self.model: Optional[CrossEncoder] = None
        
        self.log_operation(
            "init",
            status="completed",
            model_name=self.model_name,
            device=self.device
        )
    
    def load_model(self) -> None:
        """Load the cross-encoder model."""
        if self.model is not None:
            return
        
        self.log_operation("load_model", status="started", model=self.model_name)
        
        try:
            self.model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=512
            )
            
            self.log_operation(
                "load_model",
                status="completed",
                model=self.model_name
            )
            
        except Exception as e:
            self.log_error(e, "load_model", model=self.model_name)
            raise
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Re-rank documents based on relevance to query.
        
        Args:
            query: Search query
            documents: List of retrieved documents with metadata
            top_k: Number of top results to return (uses settings default if None)
            
        Returns:
            Re-ranked list of documents with updated scores
        """
        if not documents:
            return []
        
        # Ensure model is loaded
        if self.model is None:
            self.load_model()
        
        top_k = top_k or settings.reranker_top_k
        
        self.log_operation(
            "rerank",
            status="started",
            num_documents=len(documents),
            top_k=top_k
        )
        
        try:
            import time
            start_time = time.time()
            
            # Prepare query-document pairs
            pairs = [(query, doc.get("content", "")) for doc in documents]
            
            # Get cross-encoder scores
            scores = self.model.predict(pairs, show_progress_bar=False)
            
            # Add scores to documents
            for doc, score in zip(documents, scores):
                doc["rerank_score"] = float(score)
                # Keep original score for comparison
                if "score" in doc:
                    doc["original_score"] = doc["score"]
                doc["score"] = float(score)
            
            # Sort by rerank score
            reranked = sorted(
                documents,
                key=lambda x: x["rerank_score"],
                reverse=True
            )
            
            # Return top-k
            result = reranked[:top_k]
            
            duration = time.time() - start_time
            
            self.log_operation(
                "rerank",
                status="completed",
                num_documents=len(documents),
                top_k=len(result),
                duration=duration
            )
            
            return result
            
        except Exception as e:
            self.log_error(e, "rerank", num_documents=len(documents))
            # Return original documents if re-ranking fails
            self.logger.warning("Re-ranking failed, returning original documents")
            return documents[:top_k]
    
    def score_pairs(
        self,
        query_document_pairs: List[Tuple[str, str]]
    ) -> np.ndarray:
        """
        Score multiple query-document pairs.
        
        Args:
            query_document_pairs: List of (query, document) tuples
            
        Returns:
            Array of relevance scores
        """
        if self.model is None:
            self.load_model()
        
        scores = self.model.predict(
            query_document_pairs,
            show_progress_bar=False
        )
        
        return scores
    
    def __del__(self) -> None:
        """Cleanup when object is destroyed."""
        if self.model is not None:
            del self.model
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class RerankerEnsemble(LoggerMixin):
    """
    Ensemble of multiple re-rankers for improved accuracy.
    Combines scores from multiple models.
    """
    
    def __init__(
        self,
        rerankers: List[Reranker],
        weights: Optional[List[float]] = None
    ) -> None:
        """
        Initialize ensemble re-ranker.
        
        Args:
            rerankers: List of Reranker instances
            weights: Optional weights for each reranker (default: equal weights)
        """
        super().__init__()
        
        self.rerankers = rerankers
        
        if weights is None:
            weights = [1.0 / len(rerankers)] * len(rerankers)
        
        if len(weights) != len(rerankers):
            raise ValueError("Number of weights must match number of rerankers")
        
        if abs(sum(weights) - 1.0) > 0.01:
            raise ValueError("Weights must sum to 1.0")
        
        self.weights = weights
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Re-rank using ensemble of models.
        
        Args:
            query: Search query
            documents: List of documents
            top_k: Number of results to return
            
        Returns:
            Re-ranked documents
        """
        if not documents:
            return []
        
        top_k = top_k or settings.reranker_top_k
        
        # Get scores from each reranker
        all_scores = []
        for reranker in self.rerankers:
            pairs = [(query, doc.get("content", "")) for doc in documents]
            scores = reranker.score_pairs(pairs)
            all_scores.append(scores)
        
        # Combine scores with weights
        combined_scores = np.zeros(len(documents))
        for scores, weight in zip(all_scores, self.weights):
            # Normalize scores to [0, 1]
            normalized = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            combined_scores += normalized * weight
        
        # Add combined scores to documents
        for doc, score in zip(documents, combined_scores):
            doc["ensemble_score"] = float(score)
            doc["score"] = float(score)
        
        # Sort and return top-k
        reranked = sorted(
            documents,
            key=lambda x: x["ensemble_score"],
            reverse=True
        )
        
        return reranked[:top_k]


class AdaptiveReranker(LoggerMixin):
    """
    Adaptive re-ranker that decides when to apply re-ranking.
    Saves computation by only re-ranking when needed.
    """
    
    def __init__(
        self,
        reranker: Reranker,
        confidence_threshold: float = 0.8,
        score_gap_threshold: float = 0.1
    ) -> None:
        """
        Initialize adaptive re-ranker.
        
        Args:
            reranker: Base reranker
            confidence_threshold: Skip re-ranking if top result score > threshold
            score_gap_threshold: Skip re-ranking if gap between top results < threshold
        """
        super().__init__()
        
        self.reranker = reranker
        self.confidence_threshold = confidence_threshold
        self.score_gap_threshold = score_gap_threshold
    
    def should_rerank(self, documents: List[Dict[str, Any]]) -> bool:
        """
        Decide if re-ranking is needed.
        
        Args:
            documents: Retrieved documents with scores
            
        Returns:
            True if re-ranking should be applied
        """
        if len(documents) < 2:
            return False
        
        # Check if top result has high confidence
        top_score = documents[0].get("score", 0)
        if top_score > self.confidence_threshold:
            self.logger.debug("Skipping re-ranking: high confidence top result")
            return False
        
        # Check if there's a clear winner
        second_score = documents[1].get("score", 0)
        score_gap = top_score - second_score
        if score_gap > self.score_gap_threshold:
            self.logger.debug("Skipping re-ranking: clear winner")
            return False
        
        return True
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Adaptively re-rank documents.
        
        Args:
            query: Search query
            documents: Retrieved documents
            top_k: Number of results to return
            
        Returns:
            Re-ranked or original documents
        """
        if self.should_rerank(documents):
            self.logger.debug("Applying re-ranking")
            return self.reranker.rerank(query, documents, top_k)
        else:
            self.logger.debug("Skipping re-ranking")
            top_k = top_k or settings.reranker_top_k
            return documents[:top_k]

# Made with Bob
