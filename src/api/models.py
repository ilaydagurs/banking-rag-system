"""
Pydantic models for API request/response validation.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request model for RAG query."""
    
    question: str = Field(
        ...,
        description="User's question",
        min_length=1,
        max_length=1000,
        examples=["Kredi kartı başvurusu nasıl yapılır?"]
    )
    top_k: Optional[int] = Field(
        default=5,
        description="Number of source documents to return",
        ge=1,
        le=20
    )
    include_sources: bool = Field(
        default=True,
        description="Whether to include source documents in response"
    )
    language: Optional[str] = Field(
        default="tr",
        description="Response language (tr or en)"
    )


class Source(BaseModel):
    """Source document model."""
    
    id: int = Field(..., description="Source ID")
    content: str = Field(..., description="Source content excerpt")
    score: float = Field(..., description="Relevance score")
    source_file: str = Field(..., description="Source file name")
    chunk_id: str = Field(..., description="Chunk identifier")
    page: Optional[int] = Field(None, description="Page number if available")
    section: Optional[str] = Field(None, description="Section name if available")


class QueryResponse(BaseModel):
    """Response model for RAG query."""
    
    answer: str = Field(..., description="Generated answer")
    sources: List[Source] = Field(
        default=[],
        description="Source documents used"
    )
    metadata: Dict[str, Any] = Field(
        default={},
        description="Additional metadata"
    )
    timestamp: str = Field(..., description="Response timestamp")


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    components: Dict[str, str] = Field(
        default={},
        description="Component health status"
    )


class StatsResponse(BaseModel):
    """Statistics response."""
    
    vector_store_size: int = Field(..., description="Number of vectors in store")
    bm25_index_size: int = Field(..., description="Number of documents in BM25 index")
    embedding_dimension: int = Field(..., description="Embedding dimension")
    model_info: Dict[str, Any] = Field(..., description="LLM model information")


class ErrorResponse(BaseModel):
    """Error response model."""
    
    error: str = Field(..., description="Error message")
    error_type: str = Field(..., description="Error type")
    timestamp: str = Field(..., description="Error timestamp")


class BatchQueryRequest(BaseModel):
    """Request model for batch queries."""
    
    questions: List[str] = Field(
        ...,
        description="List of questions",
        min_length=1,
        max_length=100
    )
    top_k: Optional[int] = Field(
        default=5,
        description="Number of sources per question",
        ge=1,
        le=20
    )


class BatchQueryResponse(BaseModel):
    """Response model for batch queries."""
    
    responses: List[QueryResponse] = Field(
        ...,
        description="List of responses"
    )
    total_questions: int = Field(..., description="Total number of questions")
    successful: int = Field(..., description="Number of successful responses")
    failed: int = Field(..., description="Number of failed responses")

# Made with Bob
