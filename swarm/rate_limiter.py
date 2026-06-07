"""
Rate limiting and retry mechanism for Swarm API calls.
Handles OpenAI API rate limits with exponential backoff.
"""
import time
import logging
from collections import deque
from datetime import datetime
from typing import Optional, Callable, Any
from functools import wraps

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Token bucket rate limiter for API calls.

    Args:
        max_requests: Maximum requests per time window
        time_window: Time window in seconds
    """

    def __init__(self, max_requests: int = 60, time_window: int = 60):
        self.max_requests = max_requests
        self.time_window = time_window
        self._timestamps: deque = deque()
        self._total_waited = 0.0
        self._total_throttled = 0

    def acquire(self):
        """Wait until a request slot is available."""
        now = time.time()
        # Remove timestamps outside the window
        while self._timestamps and self._timestamps[0] < now - self.time_window:
            self._timestamps.popleft()

        if len(self._timestamps) >= self.max_requests:
            # Calculate wait time
            oldest = self._timestamps[0]
            wait_time = oldest + self.time_window - now
            if wait_time > 0:
                logger.info(f"Rate limit reached, waiting {wait_time:.2f}s")
                self._total_waited += wait_time
                self._total_throttled += 1
                time.sleep(wait_time)

        self._timestamps.append(time.time())

    def get_stats(self) -> dict:
        return {
            "max_requests": self.max_requests,
            "time_window": self.time_window,
            "total_throttled": self._total_throttled,
            "total_waited_seconds": round(self._total_waited, 2),
        }


class RetryHandler:
    """
    Retry handler with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Base delay in seconds between retries
        max_delay: Maximum delay in seconds
        retryable_exceptions: Tuple of exception types to retry on
    """

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        retryable_exceptions: tuple = (Exception,),
    ):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.retryable_exceptions = retryable_exceptions
        self._retry_counts: dict = {}
        self._total_retries = 0

    def execute_with_retry(self, func: Callable, *args, **kwargs) -> Any:
        """Execute a function with automatic retry on failure."""
        last_exception = None
        for attempt in range(self.max_retries + 1):
            try:
                result = func(*args, **kwargs)
                if attempt > 0:
                    logger.info(f"Succeeded after {attempt} retries")
                return result
            except self.retryable_exceptions as e:
                last_exception = e
                if attempt < self.max_retries:
                    delay = min(self.base_delay * (2 ** attempt), self.max_delay)
                    logger.warning(
                        f"Attempt {attempt + 1}/{self.max_retries + 1} failed: {str(e)}. "
                        f"Retrying in {delay:.2f}s..."
                    )
                    time.sleep(delay)
                    self._total_retries += 1
                else:
                    logger.error(
                        f"All {self.max_retries + 1} attempts failed. Last error: {str(e)}"
                    )
        raise last_exception

    def get_stats(self) -> dict:
        return {
            "max_retries": self.max_retries,
            "base_delay": self.base_delay,
            "max_delay": self.max_delay,
            "total_retries": self._total_retries,
        }


def with_rate_limit_and_retry(
    rate_limiter: Optional[RateLimiter] = None,
    retry_handler: Optional[RetryHandler] = None,
):
    """Decorator to add rate limiting and retry to a function."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if rate_limiter:
                rate_limiter.acquire()
            if retry_handler:
                return retry_handler.execute_with_retry(func, *args, **kwargs)
            return func(*args, **kwargs)
        return wrapper
    return decorator
