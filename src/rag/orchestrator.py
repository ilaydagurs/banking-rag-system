"""
RAG Orchestrator - Main pipeline coordinator.
Orchestrates the entire RAG workflow from query to response.
"""

from typing import List, Dict, Any, Optional
import time

from src.embeddings.embedding_model import EmbeddingModel
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.llm.llm_interface import BaseLLM
from src.config.prompts import prompt_templates
from src.config.settings import settings
from src.utils.logger import LoggerMixin
from src.rag.response_formatter import ResponseFormatter


class RAGOrchestrator(LoggerMixin):
    """
    Orchestrates the complete RAG pipeline.
    
    Pipeline Flow:
    1. Query → Embedding
    2. Hybrid Retrieval (Dense + Sparse)
    3. Re-ranking
    4. Context Preparation
    5. LLM Generation
    6. Response Formatting
    """
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        retriever: HybridRetriever,
        reranker: Reranker,
        llm: BaseLLM,
        min_relevance_score: float = 0.3,
        language: str = "tr"
    ) -> None:
        """
        Initialize RAG orchestrator.
        
        Args:
            embedding_model: Embedding model for query encoding
            retriever: Hybrid retriever for document retrieval
            reranker: Re-ranker for improving retrieval quality
            llm: Language model for response generation
            min_relevance_score: Minimum score threshold for retrieved documents
            language: Response language (tr or en)
        """
        super().__init__()
        
        self.embedding_model = embedding_model
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.min_relevance_score = min_relevance_score
        self.language = language
        self.formatter = ResponseFormatter()
        
        self.log_operation(
            "init",
            status="completed",
            language=language
        )
    
    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        include_sources: bool = True,
        stream: bool = False
    ) -> Dict[str, Any]:
        """
        Process a user query through the complete RAG pipeline.
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve
            include_sources: Whether to include source documents in response
            stream: Whether to stream the response
            
        Returns:
            Dictionary containing answer and metadata
        """
        start_time = time.time()
        top_k = top_k or settings.reranker_top_k
        
        self.log_operation(
            "query",
            status="started",
            question_length=len(question),
            top_k=top_k
        )
        
        try:
            # Step 1: Generate query embedding
            self.logger.info("Step 1: Generating query embedding")
            query_embedding = self.embedding_model.encode(question)
            
            # Step 2: Retrieve relevant documents
            self.logger.info("Step 2: Retrieving documents")
            retrieved_docs = self.retriever.search(
                query=question,
                query_embedding=query_embedding,
                top_k=settings.retrieval_top_k
            )
            
            if not retrieved_docs:
                self.logger.warning("No documents retrieved")
                return self._create_no_answer_response(question)
            
            # Step 3: Re-rank documents
            self.logger.info(f"Step 3: Re-ranking {len(retrieved_docs)} documents")
            reranked_docs = self.reranker.rerank(
                query=question,
                documents=retrieved_docs,
                top_k=top_k
            )
            
            # Step 4: Filter by relevance score
            filtered_docs = [
                doc for doc in reranked_docs
                if doc.get("score", 0) >= self.min_relevance_score
            ]
            
            if not filtered_docs:
                self.logger.warning("No documents passed relevance threshold")
                return self._create_no_answer_response(question)
            
            self.logger.info(f"Step 4: {len(filtered_docs)} documents passed threshold")
            
            # Step 5: Generate response
            self.logger.info("Step 5: Generating LLM response")
            
            if stream:
                # For streaming, return generator
                return self._generate_streaming_response(
                    question=question,
                    context_docs=filtered_docs,
                    include_sources=include_sources
                )
            else:
                response = self._generate_response(
                    question=question,
                    context_docs=filtered_docs
                )
            
            # Step 6: Format response
            duration = time.time() - start_time
            
            formatted_response = self.formatter.format_response(
                answer=response.content,
                sources=filtered_docs if include_sources else [],
                metadata={
                    "question": question,
                    "num_sources": len(filtered_docs),
                    "model": response.model,
                    "tokens": {
                        "prompt": response.prompt_tokens,
                        "completion": response.completion_tokens,
                        "total": response.total_tokens
                    },
                    "duration": duration,
                    "language": self.language
                }
            )
            
            self.log_operation(
                "query",
                status="completed",
                num_sources=len(filtered_docs),
                duration=duration
            )
            
            return formatted_response
            
        except Exception as e:
            self.log_error(e, "query", question=question)
            return self._create_error_response(question, str(e))
    
    def _generate_response(
        self,
        question: str,
        context_docs: List[Dict[str, Any]]
    ) -> Any:
        """
        Generate LLM response with context.
        
        Args:
            question: User's question
            context_docs: Retrieved and ranked context documents
            
        Returns:
            LLM response
        """
        # Prepare prompt with context
        prompt = prompt_templates.get_rag_prompt(
            query=question,
            context_chunks=context_docs,
            language=self.language
        )
        
        # Generate response
        response = self.llm.generate(prompt)
        
        return response
    
    def _generate_streaming_response(
        self,
        question: str,
        context_docs: List[Dict[str, Any]],
        include_sources: bool
    ) -> Dict[str, Any]:
        """
        Generate streaming response.
        
        Args:
            question: User's question
            context_docs: Context documents
            include_sources: Whether to include sources
            
        Returns:
            Dictionary with stream generator and metadata
        """
        # Prepare prompt
        prompt = prompt_templates.get_rag_prompt(
            query=question,
            context_chunks=context_docs,
            language=self.language
        )
        
        # Get stream generator
        stream = self.llm.generate_stream(prompt)
        
        return {
            "stream": stream,
            "sources": context_docs if include_sources else [],
            "metadata": {
                "question": question,
                "num_sources": len(context_docs),
                "language": self.language
            }
        }
    
    def _create_no_answer_response(self, question: str) -> Dict[str, Any]:
        """
        Create response when no relevant documents are found.
        
        Args:
            question: User's question
            
        Returns:
            Formatted no-answer response
        """
        no_answer_text = prompt_templates.get_no_answer_response(self.language)
        
        return self.formatter.format_response(
            answer=no_answer_text,
            sources=[],
            metadata={
                "question": question,
                "num_sources": 0,
                "status": "no_relevant_documents",
                "language": self.language
            }
        )
    
    def _create_error_response(self, question: str, error: str) -> Dict[str, Any]:
        """
        Create error response.
        
        Args:
            question: User's question
            error: Error message
            
        Returns:
            Formatted error response
        """
        if self.language == "tr":
            error_text = f"Üzgünüm, sorunuzu işlerken bir hata oluştu: {error}"
        else:
            error_text = f"I'm sorry, an error occurred while processing your question: {error}"
        
        return self.formatter.format_response(
            answer=error_text,
            sources=[],
            metadata={
                "question": question,
                "status": "error",
                "error": error,
                "language": self.language
            }
        )
    
    def batch_query(
        self,
        questions: List[str],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch.
        
        Args:
            questions: List of questions
            top_k: Number of documents per query
            
        Returns:
            List of responses
        """
        self.log_operation(
            "batch_query",
            status="started",
            num_questions=len(questions)
        )
        
        responses = []
        for question in questions:
            try:
                response = self.query(question, top_k=top_k)
                responses.append(response)
            except Exception as e:
                self.log_error(e, "batch_query_item", question=question)
                responses.append(self._create_error_response(question, str(e)))
        
        self.log_operation(
            "batch_query",
            status="completed",
            num_questions=len(questions),
            num_successful=sum(1 for r in responses if r.get("metadata", {}).get("status") != "error")
        )
        
        return responses
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the RAG system.
        
        Returns:
            Dictionary of statistics
        """
        return {
            "retriever": self.retriever.get_statistics(),
            "llm": self.llm.get_model_info(),
            "embedding_dimension": self.embedding_model.get_embedding_dimension(),
            "min_relevance_score": self.min_relevance_score,
            "language": self.language
        }

# Made with Bob
