"""
BM25 (Best Matching 25) sparse retrieval implementation.
Provides keyword-based search to complement dense retrieval.
"""

from typing import List, Dict, Any, Optional
import numpy as np
from rank_bm25 import BM25Okapi
import re

from src.utils.logger import LoggerMixin


class BM25Retriever(LoggerMixin):
    """
    BM25-based sparse retrieval for keyword matching.
    Complements dense retrieval in hybrid search.
    """
    
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25
    ) -> None:
        """
        Initialize BM25 retriever.
        
        Args:
            k1: Controls term frequency saturation (default: 1.5)
            b: Controls document length normalization (default: 0.75)
            epsilon: Floor value for IDF (default: 0.25)
        """
        super().__init__()
        
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        
        self.bm25: Optional[BM25Okapi] = None
        self.corpus: List[str] = []
        self.metadata: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters but keep Turkish characters
        text = re.sub(r'[^\w\sğüşıöçĞÜŞİÖÇ]', ' ', text)
        
        # Split into tokens
        tokens = text.split()
        
        # Remove very short tokens
        tokens = [t for t in tokens if len(t) > 1]
        
        return tokens
    
    def index(
        self,
        documents: List[str],
        metadata: List[Dict[str, Any]]
    ) -> None:
        """
        Index documents for BM25 search.
        
        Args:
            documents: List of document texts
            metadata: List of metadata dictionaries
        """
        if len(documents) != len(metadata):
            raise ValueError("Number of documents must match number of metadata entries")
        
        self.log_operation(
            "index",
            status="started",
            num_documents=len(documents)
        )
        
        self.corpus = documents
        self.metadata = metadata
        
        # Tokenize corpus
        self.tokenized_corpus = [self._tokenize(doc) for doc in documents]
        
        # Create BM25 index
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=self.k1,
            b=self.b,
            epsilon=self.epsilon
        )
        
        self.log_operation(
            "index",
            status="completed",
            num_documents=len(documents)
        )
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        return_scores: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Search for documents matching the query.
        
        Args:
            query: Search query
            top_k: Number of results to return
            return_scores: Whether to include BM25 scores
            
        Returns:
            List of results with metadata and optional scores
        """
        if self.bm25 is None or not self.corpus:
            self.logger.warning("BM25 index is empty")
            return []
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        if not query_tokens:
            self.logger.warning("Query produced no tokens")
            return []
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Build results
        results = []
        for idx in top_indices:
            score = scores[idx]
            
            # Skip very low scores
            if score < 0.01:
                continue
            
            result = {
                "content": self.corpus[idx],
                "metadata": self.metadata[idx],
                "index": int(idx)
            }
            
            if return_scores:
                result["score"] = float(score)
            
            results.append(result)
        
        self.log_operation(
            "search",
            status="completed",
            query_length=len(query_tokens),
            results_found=len(results)
        )
        
        return results
    
    def batch_search(
        self,
        queries: List[str],
        top_k: int = 10
    ) -> List[List[Dict[str, Any]]]:
        """
        Search for multiple queries at once.
        
        Args:
            queries: List of search queries
            top_k: Number of results per query
            
        Returns:
            List of result lists, one per query
        """
        return [self.search(query, top_k) for query in queries]
    
    def add_documents(
        self,
        documents: List[str],
        metadata: List[Dict[str, Any]]
    ) -> None:
        """
        Add new documents to existing index.
        Note: This requires re-indexing all documents.
        
        Args:
            documents: New documents to add
            metadata: Metadata for new documents
        """
        self.corpus.extend(documents)
        self.metadata.extend(metadata)
        
        # Re-index everything
        self.tokenized_corpus = [self._tokenize(doc) for doc in self.corpus]
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=self.k1,
            b=self.b,
            epsilon=self.epsilon
        )
        
        self.logger.info(f"Added {len(documents)} documents, total: {len(self.corpus)}")
    
    def clear(self) -> None:
        """Clear the BM25 index."""
        self.bm25 = None
        self.corpus = []
        self.metadata = []
        self.tokenized_corpus = []
        self.logger.info("BM25 index cleared")
    
    def size(self) -> int:
        """Get the number of documents in the index."""
        return len(self.corpus)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the BM25 index.
        
        Returns:
            Dictionary of statistics
        """
        if not self.corpus:
            return {
                "total_documents": 0,
                "avg_doc_length": 0,
                "vocabulary_size": 0
            }
        
        doc_lengths = [len(tokens) for tokens in self.tokenized_corpus]
        vocabulary = set()
        for tokens in self.tokenized_corpus:
            vocabulary.update(tokens)
        
        return {
            "total_documents": len(self.corpus),
            "avg_doc_length": np.mean(doc_lengths),
            "min_doc_length": np.min(doc_lengths),
            "max_doc_length": np.max(doc_lengths),
            "vocabulary_size": len(vocabulary),
            "k1": self.k1,
            "b": self.b,
            "epsilon": self.epsilon
        }

# Made with Bob
