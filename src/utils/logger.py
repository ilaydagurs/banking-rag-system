"""
Logging configuration for the RAG system.
Uses structlog for structured logging with JSON output support.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict
import structlog
from structlog.types import EventDict, Processor

from src.config.settings import settings


def add_app_context(logger: Any, method_name: str, event_dict: EventDict) -> EventDict:
    """
    Add application context to log entries.
    
    Args:
        logger: Logger instance
        method_name: Method name
        event_dict: Event dictionary
        
    Returns:
        Updated event dictionary
    """
    event_dict["app"] = "banking-rag-system"
    event_dict["environment"] = "production"  # Can be made configurable
    return event_dict


def setup_logging() -> None:
    """
    Configure structured logging for the application.
    Sets up both console and file handlers with appropriate formatting.
    """
    # Create logs directory if it doesn't exist
    log_file_path = Path(settings.log_file)
    log_file_path.parent.mkdir(parents=True, exist_ok=True)

    # Configure structlog processors
    processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        add_app_context,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    # Add appropriate renderer based on environment
    if sys.stderr.isatty():
        # Console output with colors for development
        processors.append(structlog.dev.ConsoleRenderer())
    else:
        # JSON output for production
        processors.append(structlog.processors.JSONRenderer())

    # Configure structlog
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure standard library logging
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, settings.log_level),
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(settings.log_file, encoding="utf-8"),
        ],
    )

    # Set log levels for noisy libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Get a logger instance for a specific module.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Configured logger instance
    """
    return structlog.get_logger(name)


class LoggerMixin:
    """
    Mixin class to add logging capability to any class.
    Usage: class MyClass(LoggerMixin): ...
    """

    @property
    def logger(self) -> structlog.stdlib.BoundLogger:
        """Get logger instance for this class."""
        if not hasattr(self, "_logger"):
            self._logger = get_logger(self.__class__.__name__)
        return self._logger

    def log_operation(
        self,
        operation: str,
        status: str = "started",
        **kwargs: Any
    ) -> None:
        """
        Log an operation with structured data.
        
        Args:
            operation: Operation name
            status: Operation status (started, completed, failed)
            **kwargs: Additional context to log
        """
        self.logger.info(
            f"Operation {status}",
            operation=operation,
            status=status,
            **kwargs
        )

    def log_error(
        self,
        error: Exception,
        operation: str,
        **kwargs: Any
    ) -> None:
        """
        Log an error with context.
        
        Args:
            error: Exception that occurred
            operation: Operation that failed
            **kwargs: Additional context
        """
        self.logger.error(
            f"Operation failed: {operation}",
            operation=operation,
            error_type=type(error).__name__,
            error_message=str(error),
            **kwargs,
            exc_info=True
        )

    def log_metric(
        self,
        metric_name: str,
        value: float,
        **kwargs: Any
    ) -> None:
        """
        Log a metric value.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            **kwargs: Additional context
        """
        self.logger.info(
            "Metric recorded",
            metric=metric_name,
            value=value,
            **kwargs
        )


# Initialize logging on module import
setup_logging()

# Export commonly used logger
logger = get_logger(__name__)

# Made with Bob
