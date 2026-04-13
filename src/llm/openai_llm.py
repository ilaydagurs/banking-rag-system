"""
OpenAI LLM implementation.
Supports GPT-4, GPT-3.5, and other OpenAI models.
"""

from typing import Optional, Any, Iterator
import time
from openai import OpenAI
import tiktoken

from src.llm.llm_interface import BaseLLM, LLMResponse
from src.config.settings import settings
from src.utils.logger import LoggerMixin
from src.utils.monitoring import metrics


class OpenAILLM(BaseLLM, LoggerMixin):
    """
    OpenAI API implementation for LLM operations.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> None:
        """
        Initialize OpenAI LLM.
        
        Args:
            api_key: OpenAI API key (uses settings default if None)
            model: Model name (uses settings default if None)
            temperature: Default temperature (uses settings default if None)
            max_tokens: Default max tokens (uses settings default if None)
        """
        super().__init__()
        
        self.api_key = api_key or settings.openai_api_key
        self.model = model or settings.openai_model
        self.default_temperature = temperature or settings.openai_temperature
        self.default_max_tokens = max_tokens or settings.openai_max_tokens
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required")
        
        # Initialize client
        self.client = OpenAI(api_key=self.api_key)
        
        # Initialize tokenizer
        try:
            self.tokenizer = tiktoken.encoding_for_model(self.model)
        except KeyError:
            # Fallback to cl100k_base for newer models
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        self.log_operation(
            "init",
            status="completed",
            model=self.model
        )
    
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any
    ) -> LLMResponse:
        """
        Generate text completion using OpenAI API.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional OpenAI parameters
            
        Returns:
            LLMResponse object
        """
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        
        self.log_operation(
            "generate",
            status="started",
            model=self.model,
            prompt_length=len(prompt)
        )
        
        start_time = time.time()
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            
            duration = time.time() - start_time
            
            # Extract response data
            content = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens
            total_tokens = response.usage.total_tokens
            
            # Record metrics
            metrics.record_llm_call(
                provider="openai",
                model=self.model,
                duration=duration,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                status="success"
            )
            
            self.log_operation(
                "generate",
                status="completed",
                model=self.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                duration=duration
            )
            
            return LLMResponse(
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                model=self.model,
                finish_reason=finish_reason,
                metadata={
                    "duration": duration,
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }
            )
            
        except Exception as e:
            duration = time.time() - start_time
            
            # Record failed metric
            metrics.record_llm_call(
                provider="openai",
                model=self.model,
                duration=duration,
                prompt_tokens=0,
                completion_tokens=0,
                status="error"
            )
            
            self.log_error(e, "generate", model=self.model)
            raise
    
    def generate_stream(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any
    ) -> Iterator[str]:
        """
        Generate text completion with streaming.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional OpenAI parameters
            
        Yields:
            Chunks of generated text
        """
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                **kwargs
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            self.log_error(e, "generate_stream", model=self.model)
            raise
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text using tiktoken.
        
        Args:
            text: Input text
            
        Returns:
            Number of tokens
        """
        try:
            return len(self.tokenizer.encode(text))
        except Exception as e:
            self.logger.warning(f"Token counting failed: {e}")
            # Fallback: rough estimate (1 token ≈ 4 characters)
            return len(text) // 4
    
    def get_model_info(self) -> dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "provider": "openai",
            "model": self.model,
            "default_temperature": self.default_temperature,
            "default_max_tokens": self.default_max_tokens,
            "supports_streaming": True,
            "supports_function_calling": "gpt-4" in self.model or "gpt-3.5" in self.model
        }


class OpenAILLMWithRetry(OpenAILLM):
    """
    OpenAI LLM with automatic retry logic for rate limits and transient errors.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ) -> None:
        """
        Initialize OpenAI LLM with retry.
        
        Args:
            api_key: OpenAI API key
            model: Model name
            temperature: Default temperature
            max_tokens: Default max tokens
            max_retries: Maximum number of retries
            retry_delay: Initial delay between retries (exponential backoff)
        """
        super().__init__(api_key, model, temperature, max_tokens)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
    
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any
    ) -> LLMResponse:
        """
        Generate with automatic retry on failures.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse object
        """
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                return super().generate(prompt, temperature, max_tokens, **kwargs)
            except Exception as e:
                last_exception = e
                
                # Check if we should retry
                error_str = str(e).lower()
                if "rate limit" in error_str or "timeout" in error_str or "connection" in error_str:
                    if attempt < self.max_retries - 1:
                        delay = self.retry_delay * (2 ** attempt)  # Exponential backoff
                        self.logger.warning(
                            f"Attempt {attempt + 1} failed, retrying in {delay}s: {e}"
                        )
                        time.sleep(delay)
                        continue
                
                # Don't retry for other errors
                raise
        
        # All retries exhausted
        raise last_exception

# Made with Bob
