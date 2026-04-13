"""
Response formatter for RAG outputs.
Formats answers with source citations and metadata.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime


class ResponseFormatter:
    """
    Formats RAG responses with sources and metadata.
    """
    
    def format_response(
        self,
        answer: str,
        sources: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Format RAG response with answer, sources, and metadata.
        
        Args:
            answer: Generated answer text
            sources: List of source documents
            metadata: Additional metadata
            
        Returns:
            Formatted response dictionary
        """
        formatted_sources = self._format_sources(sources)
        
        response = {
            "answer": answer,
            "sources": formatted_sources,
            "metadata": metadata or {},
            "timestamp": datetime.utcnow().isoformat()
        }
        
        return response
    
    def _format_sources(
        self,
        sources: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Format source documents for response.
        
        Args:
            sources: Raw source documents
            
        Returns:
            Formatted source list
        """
        formatted = []
        
        for idx, source in enumerate(sources, 1):
            metadata = source.get("metadata", {})
            
            formatted_source = {
                "id": idx,
                "content": source.get("content", "")[:500],  # Truncate for brevity
                "score": round(source.get("score", 0), 4),
                "source_file": metadata.get("source", "Unknown"),
                "chunk_id": metadata.get("chunk_id", f"chunk_{idx}")
            }
            
            # Add optional metadata if available
            if "page" in metadata:
                formatted_source["page"] = metadata["page"]
            
            if "section" in metadata:
                formatted_source["section"] = metadata["section"]
            
            formatted.append(formatted_source)
        
        return formatted
    
    def format_streaming_chunk(
        self,
        chunk: str,
        is_final: bool = False
    ) -> Dict[str, Any]:
        """
        Format a streaming response chunk.
        
        Args:
            chunk: Text chunk
            is_final: Whether this is the final chunk
            
        Returns:
            Formatted chunk dictionary
        """
        return {
            "chunk": chunk,
            "is_final": is_final,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def format_error(
        self,
        error_message: str,
        error_type: str = "general"
    ) -> Dict[str, Any]:
        """
        Format error response.
        
        Args:
            error_message: Error message
            error_type: Type of error
            
        Returns:
            Formatted error response
        """
        return {
            "error": error_message,
            "error_type": error_type,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def format_with_citations(
        self,
        answer: str,
        sources: List[Dict[str, Any]]
    ) -> str:
        """
        Format answer with inline citations.
        
        Args:
            answer: Generated answer
            sources: Source documents
            
        Returns:
            Answer with citations appended
        """
        if not sources:
            return answer
        
        # Add citations section
        citations = "\n\n**Kaynaklar:**\n"
        for idx, source in enumerate(sources, 1):
            metadata = source.get("metadata", {})
            source_file = metadata.get("source", "Unknown")
            score = source.get("score", 0)
            
            citations += f"{idx}. {source_file} (Relevance: {score:.2f})\n"
        
        return answer + citations

# Made with Bob
