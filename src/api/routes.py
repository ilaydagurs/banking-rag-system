"""
API routes for Banking RAG System.
"""

from fastapi import APIRouter, HTTPException, status
from typing import Dict, Any

from src.api.models import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    StatsResponse,
    ErrorResponse
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Create router
router = APIRouter()

# Global RAG orchestrator (will be initialized on first request)
_rag_orchestrator = None


def get_rag_orchestrator():
    """
    Get or initialize RAG orchestrator.
    Lazy initialization to avoid loading models on startup.
    """
    global _rag_orchestrator
    
    if _rag_orchestrator is None:
        logger.info("Initializing RAG orchestrator...")
        
        try:
            from src.embeddings.embedding_model import EmbeddingModel
            from src.retrieval.vector_store import FAISSVectorStore
            from src.retrieval.bm25_retriever import BM25Retriever
            from src.retrieval.hybrid_retriever import HybridRetriever
            from src.retrieval.reranker import Reranker
            from src.llm.openai_llm import OpenAILLM
            from src.rag.orchestrator import RAGOrchestrator
            from src.config.settings import settings
            
            # Initialize components
            embedding_model = EmbeddingModel()
            
            # Load vector store
            vector_store = FAISSVectorStore(dimension=settings.embedding_dimension)
            try:
                vector_store.load()
                logger.info(f"Loaded vector store with {vector_store.size()} vectors")
            except Exception as e:
                logger.warning(f"Could not load vector store: {e}")
                logger.warning("Please run 'python scripts/build_index.py' first")
            
            # Load BM25 retriever
            bm25_retriever = BM25Retriever()
            # Note: BM25 index should be built along with vector store
            
            # Create hybrid retriever
            retriever = HybridRetriever(
                vector_store=vector_store,
                bm25_retriever=bm25_retriever
            )
            
            # Initialize re-ranker
            reranker = Reranker()
            
            # Initialize LLM
            llm = OpenAILLM()
            
            # Create orchestrator
            _rag_orchestrator = RAGOrchestrator(
                embedding_model=embedding_model,
                retriever=retriever,
                reranker=reranker,
                llm=llm
            )
            
            logger.info("RAG orchestrator initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG orchestrator: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to initialize system: {str(e)}"
            )
    
    return _rag_orchestrator


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> Dict[str, Any]:
    """
    Process a user query and return answer with sources.
    
    Args:
        request: Query request with question and parameters
        
    Returns:
        Query response with answer and sources
    """
    try:
        logger.info(f"Received query: {request.question[:100]}...")
        
        # Get orchestrator
        rag = get_rag_orchestrator()
        
        # Process query
        response = rag.query(
            question=request.question,
            top_k=request.top_k,
            include_sources=request.include_sources
        )
        
        logger.info(f"Query processed successfully, {len(response.get('sources', []))} sources")
        
        return response
        
    except Exception as e:
        logger.error(f"Query processing failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.get("/health", response_model=HealthResponse)
async def health() -> Dict[str, Any]:
    """
    Health check endpoint.
    
    Returns:
        Health status of the system
    """
    try:
        # Check if orchestrator can be initialized
        components = {}
        
        try:
            rag = get_rag_orchestrator()
            components["rag_orchestrator"] = "healthy"
            components["vector_store_size"] = str(rag.retriever.vector_store.size())
        except Exception as e:
            components["rag_orchestrator"] = f"unhealthy: {str(e)}"
        
        return {
            "status": "healthy" if components.get("rag_orchestrator") == "healthy" else "degraded",
            "version": "0.1.0",
            "components": components
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "version": "0.1.0",
            "components": {"error": str(e)}
        }


@router.get("/stats", response_model=StatsResponse)
async def stats() -> Dict[str, Any]:
    """
    Get system statistics.
    
    Returns:
        System statistics including vector store size, model info, etc.
    """
    try:
        rag = get_rag_orchestrator()
        stats = rag.get_statistics()
        
        return {
            "vector_store_size": stats["retriever"]["vector_store_size"],
            "bm25_index_size": stats["retriever"]["bm25_index_size"],
            "embedding_dimension": stats["embedding_dimension"],
            "model_info": stats["llm"]
        }
        
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.get("/")
async def root() -> Dict[str, str]:
    """Root endpoint for API."""
    return {
        "message": "Banking RAG API",
        "endpoints": {
            "query": "POST /api/query",
            "health": "GET /api/health",
            "stats": "GET /api/stats",
            "docs": "GET /docs"
        }
    }

# Made with Bob
