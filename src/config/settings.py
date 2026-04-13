"""
Configuration management using Pydantic Settings.
Loads configuration from environment variables with validation.
"""

from typing import Literal, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings with environment variable support.
    All settings can be overridden via .env file or environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # LLM Configuration
    llm_provider: Literal["openai", "local"] = Field(
        default="openai",
        description="LLM provider to use"
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key"
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="OpenAI model name"
    )
    openai_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Temperature for LLM generation"
    )
    openai_max_tokens: int = Field(
        default=1000,
        ge=1,
        le=4096,
        description="Maximum tokens for LLM response"
    )

    # Local LLM Configuration
    local_model_name: str = Field(
        default="llama3",
        description="Local model name for Ollama"
    )
    local_model_url: str = Field(
        default="http://localhost:11434",
        description="Local model API URL"
    )

    # Embedding Configuration
    embedding_model: str = Field(
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        description="Sentence transformer model for embeddings"
    )
    embedding_dimension: int = Field(
        default=768,
        description="Embedding vector dimension"
    )
    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=128,
        description="Batch size for embedding generation"
    )

    # Re-ranker Configuration
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model for re-ranking"
    )
    reranker_top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of documents to return after re-ranking"
    )

    # Retrieval Configuration
    retrieval_top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of documents to retrieve initially"
    )
    hybrid_search_enabled: bool = Field(
        default=True,
        description="Enable hybrid search (dense + sparse)"
    )
    dense_weight: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Weight for dense retrieval in hybrid search"
    )
    sparse_weight: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Weight for sparse retrieval in hybrid search"
    )

    # Chunking Configuration
    chunk_size: int = Field(
        default=512,
        ge=100,
        le=2000,
        description="Size of text chunks in tokens"
    )
    chunk_overlap: int = Field(
        default=50,
        ge=0,
        le=500,
        description="Overlap between chunks in tokens"
    )
    chunking_strategy: Literal["recursive", "semantic", "fixed"] = Field(
        default="recursive",
        description="Strategy for text chunking"
    )

    # Vector Store Configuration
    vector_store_type: Literal["faiss", "milvus"] = Field(
        default="faiss",
        description="Type of vector store to use"
    )
    faiss_index_path: str = Field(
        default="data/vector_store/faiss_index",
        description="Path to FAISS index file"
    )
    metadata_path: str = Field(
        default="data/vector_store/metadata.json",
        description="Path to metadata JSON file"
    )

    # API Configuration
    api_host: str = Field(
        default="0.0.0.0",
        description="API host address"
    )
    api_port: int = Field(
        default=8000,
        ge=1024,
        le=65535,
        description="API port number"
    )
    api_workers: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Number of API workers"
    )
    api_reload: bool = Field(
        default=False,
        description="Enable auto-reload for development"
    )

    # Logging Configuration
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging level"
    )
    log_file: str = Field(
        default="logs/banking_rag.log",
        description="Path to log file"
    )

    # Cache Configuration
    cache_enabled: bool = Field(
        default=False,
        description="Enable Redis caching"
    )
    redis_host: str = Field(
        default="localhost",
        description="Redis host"
    )
    redis_port: int = Field(
        default=6379,
        ge=1024,
        le=65535,
        description="Redis port"
    )
    cache_ttl: int = Field(
        default=3600,
        ge=60,
        description="Cache TTL in seconds"
    )

    # Monitoring Configuration
    enable_metrics: bool = Field(
        default=True,
        description="Enable Prometheus metrics"
    )
    metrics_port: int = Field(
        default=9090,
        ge=1024,
        le=65535,
        description="Metrics endpoint port"
    )

    # Data Paths
    raw_data_path: str = Field(
        default="data/raw",
        description="Path to raw documents"
    )
    processed_data_path: str = Field(
        default="data/processed",
        description="Path to processed chunks"
    )
    vector_store_path: str = Field(
        default="data/vector_store",
        description="Path to vector store data"
    )

    @field_validator("dense_weight", "sparse_weight")
    @classmethod
    def validate_weights(cls, v: float, info) -> float:
        """Validate that weights are between 0 and 1."""
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{info.field_name} must be between 0.0 and 1.0")
        return v

    def validate_hybrid_weights(self) -> None:
        """Validate that dense and sparse weights sum to 1.0."""
        if self.hybrid_search_enabled:
            total = self.dense_weight + self.sparse_weight
            if not abs(total - 1.0) < 0.01:  # Allow small floating point errors
                raise ValueError(
                    f"Dense weight ({self.dense_weight}) and sparse weight "
                    f"({self.sparse_weight}) must sum to 1.0, got {total}"
                )


# Global settings instance
settings = Settings()

# Validate hybrid weights on initialization
if settings.hybrid_search_enabled:
    settings.validate_hybrid_weights()

# Made with Bob
