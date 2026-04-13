"""
Local LLM implementation using Ollama.
Provides privacy-first, cost-free alternative to cloud APIs.
"""

from typing import Optional, Any, Iterator
import time
import requests

from src.llm.llm_interface import BaseLLM, LLMResponse
from src.config.settings import settings
from src.utils.logger import LoggerMixin
from src.utils.monitoring import metrics


class LocalLLM(BaseLLM, LoggerMixin):
    """
    Local LLM implementation using Ollama API.
    
    Setup Instructions:
    1. Install Ollama: https://ollama.ai
    2. Pull a model: ollama pull llama3
    3. Start Ollama server (usually runs on localhost:11434)
    """
    
    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1000
    ) -> None:
        """
        Initialize local LLM.
        
        Args:
            model: Model name (e.g., llama3, mistral)
            base_url: Ollama API base URL
            temperature: Default temperature
            max_tokens: Default max tokens
        """
        super().__init__()
        
        self.model = model or settings.local_model_name
        self.base_url = base_url or settings.local_model_url
        self.default_temperature = temperature
        self.default_max_tokens = max_tokens
        
        # Ensure base URL doesn't end with slash
        self.base_url = self.base_url.rstrip('/')
        
        self.log_operation(
            "init",
            status="completed",
            model=self.model,
            base_url=self.base_url
        )
    
    def _check_connection(self) -> bool:
        """
        Check if Ollama server is running.
        
        Returns:
            True if server is accessible
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False
    
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any
    ) -> LLMResponse:
        """
        Generate text completion using local LLM.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse object
        """
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        
        if not self._check_connection():
            raise ConnectionError(
                f"Cannot connect to Ollama server at {self.base_url}. "
                "Make sure Ollama is running."
            )
        
        self.log_operation(
            "generate",
            status="started",
            model=self.model,
            prompt_length=len(prompt)
        )
        
        start_time = time.time()
        
        try:
            # Prepare request
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                }
            }
            
            # Make request
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120
            )
            
            response.raise_for_status()
            result = response.json()
            
            duration = time.time() - start_time
            
            # Extract response data
            content = result.get("response", "")
            
            # Estimate token counts (Ollama doesn't provide exact counts)
            prompt_tokens = self.count_tokens(prompt)
            completion_tokens = self.count_tokens(content)
            total_tokens = prompt_tokens + completion_tokens
            
            # Record metrics
            metrics.record_llm_call(
                provider="local",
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
                finish_reason="stop",
                metadata={
                    "duration": duration,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "eval_count": result.get("eval_count", 0),
                    "eval_duration": result.get("eval_duration", 0)
                }
            )
            
        except Exception as e:
            duration = time.time() - start_time
            
            # Record failed metric
            metrics.record_llm_call(
                provider="local",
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
            **kwargs: Additional parameters
            
        Yields:
            Chunks of generated text
        """
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                }
            }
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                stream=True,
                timeout=120
            )
            
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    import json
                    chunk = json.loads(line)
                    if "response" in chunk:
                        yield chunk["response"]
                        
        except Exception as e:
            self.log_error(e, "generate_stream", model=self.model)
            raise
    
    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        Note: This is an approximation as Ollama doesn't provide exact tokenization.
        
        Args:
            text: Input text
            
        Returns:
            Estimated number of tokens
        """
        # Rough estimate: 1 token ≈ 4 characters for English
        # Adjust for Turkish: 1 token ≈ 3.5 characters
        return len(text) // 4
    
    def get_model_info(self) -> dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model information
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_info = next(
                    (m for m in models if m.get("name") == self.model),
                    None
                )
                
                if model_info:
                    return {
                        "provider": "local",
                        "model": self.model,
                        "size": model_info.get("size", 0),
                        "modified_at": model_info.get("modified_at", ""),
                        "default_temperature": self.default_temperature,
                        "default_max_tokens": self.default_max_tokens,
                        "supports_streaming": True,
                        "base_url": self.base_url
                    }
        except Exception as e:
            self.logger.warning(f"Failed to get model info: {e}")
        
        return {
            "provider": "local",
            "model": self.model,
            "default_temperature": self.default_temperature,
            "default_max_tokens": self.default_max_tokens,
            "supports_streaming": True,
            "base_url": self.base_url
        }

# Made with Bob
