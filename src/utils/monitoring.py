"""
Monitoring and metrics collection for the RAG system.
Uses Prometheus for metrics exposition.
"""

from typing import Callable, Any
from functools import wraps
import time
from prometheus_client import Counter, Histogram, Gauge, Info, start_http_server

from src.config.settings import settings


# Define metrics
# Request metrics
request_count = Counter(
    "rag_requests_total",
    "Total number of RAG requests",
    ["endpoint", "status"]
)

request_duration = Histogram(
    "rag_request_duration_seconds",
    "Request duration in seconds",
    ["endpoint"],
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
)

# Retrieval metrics
retrieval_count = Counter(
    "rag_retrieval_total",
    "Total number of retrieval operations",
    ["retrieval_type"]
)

retrieval_duration = Histogram(
    "rag_retrieval_duration_seconds",
    "Retrieval duration in seconds",
    ["retrieval_type"],
    buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0)
)

documents_retrieved = Histogram(
    "rag_documents_retrieved",
    "Number of documents retrieved",
    buckets=(1, 5, 10, 20, 50, 100)
)

# LLM metrics
llm_calls = Counter(
    "rag_llm_calls_total",
    "Total number of LLM API calls",
    ["provider", "model", "status"]
)

llm_duration = Histogram(
    "rag_llm_duration_seconds",
    "LLM call duration in seconds",
    ["provider", "model"],
    buckets=(0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
)

llm_tokens = Histogram(
    "rag_llm_tokens",
    "Number of tokens used in LLM calls",
    ["provider", "model", "token_type"],
    buckets=(10, 50, 100, 500, 1000, 2000, 4000)
)

# Embedding metrics
embedding_calls = Counter(
    "rag_embedding_calls_total",
    "Total number of embedding generation calls"
)

embedding_duration = Histogram(
    "rag_embedding_duration_seconds",
    "Embedding generation duration in seconds",
    buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0)
)

# Cache metrics
cache_hits = Counter(
    "rag_cache_hits_total",
    "Total number of cache hits"
)

cache_misses = Counter(
    "rag_cache_misses_total",
    "Total number of cache misses"
)

# System metrics
active_requests = Gauge(
    "rag_active_requests",
    "Number of currently active requests"
)

vector_store_size = Gauge(
    "rag_vector_store_size",
    "Number of vectors in the store"
)

# Application info
app_info = Info(
    "rag_application",
    "Application information"
)


def track_time(metric: Histogram, labels: dict = None) -> Callable:
    """
    Decorator to track execution time of a function.
    
    Args:
        metric: Prometheus Histogram metric
        labels: Optional labels for the metric
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start_time
                if labels:
                    metric.labels(**labels).observe(duration)
                else:
                    metric.observe(duration)
        
        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start_time
                if labels:
                    metric.labels(**labels).observe(duration)
                else:
                    metric.observe(duration)
        
        # Return appropriate wrapper based on function type
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    
    return decorator


def track_request(endpoint: str) -> Callable:
    """
    Decorator to track API request metrics.
    
    Args:
        endpoint: API endpoint name
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            active_requests.inc()
            start_time = time.time()
            status = "success"
            
            try:
                result = await func(*args, **kwargs)
                return result
            except Exception as e:
                status = "error"
                raise
            finally:
                duration = time.time() - start_time
                active_requests.dec()
                request_count.labels(endpoint=endpoint, status=status).inc()
                request_duration.labels(endpoint=endpoint).observe(duration)
        
        return wrapper
    return decorator


class MetricsCollector:
    """
    Centralized metrics collection and management.
    """
    
    @staticmethod
    def record_retrieval(
        retrieval_type: str,
        duration: float,
        num_documents: int
    ) -> None:
        """
        Record retrieval operation metrics.
        
        Args:
            retrieval_type: Type of retrieval (dense, sparse, hybrid)
            duration: Operation duration in seconds
            num_documents: Number of documents retrieved
        """
        retrieval_count.labels(retrieval_type=retrieval_type).inc()
        retrieval_duration.labels(retrieval_type=retrieval_type).observe(duration)
        documents_retrieved.observe(num_documents)
    
    @staticmethod
    def record_llm_call(
        provider: str,
        model: str,
        duration: float,
        prompt_tokens: int,
        completion_tokens: int,
        status: str = "success"
    ) -> None:
        """
        Record LLM API call metrics.
        
        Args:
            provider: LLM provider (openai, local)
            model: Model name
            duration: Call duration in seconds
            prompt_tokens: Number of prompt tokens
            completion_tokens: Number of completion tokens
            status: Call status (success, error)
        """
        llm_calls.labels(provider=provider, model=model, status=status).inc()
        llm_duration.labels(provider=provider, model=model).observe(duration)
        llm_tokens.labels(
            provider=provider,
            model=model,
            token_type="prompt"
        ).observe(prompt_tokens)
        llm_tokens.labels(
            provider=provider,
            model=model,
            token_type="completion"
        ).observe(completion_tokens)
    
    @staticmethod
    def record_embedding(duration: float) -> None:
        """
        Record embedding generation metrics.
        
        Args:
            duration: Generation duration in seconds
        """
        embedding_calls.inc()
        embedding_duration.observe(duration)
    
    @staticmethod
    def record_cache_hit() -> None:
        """Record a cache hit."""
        cache_hits.inc()
    
    @staticmethod
    def record_cache_miss() -> None:
        """Record a cache miss."""
        cache_misses.inc()
    
    @staticmethod
    def update_vector_store_size(size: int) -> None:
        """
        Update vector store size metric.
        
        Args:
            size: Number of vectors in store
        """
        vector_store_size.set(size)


def start_metrics_server() -> None:
    """
    Start Prometheus metrics HTTP server.
    Should be called once at application startup.
    """
    if settings.enable_metrics:
        start_http_server(settings.metrics_port)
        
        # Set application info
        app_info.info({
            "version": "0.1.0",
            "llm_provider": settings.llm_provider,
            "embedding_model": settings.embedding_model,
            "vector_store": settings.vector_store_type
        })


# Global metrics collector instance
metrics = MetricsCollector()

# Made with Bob
