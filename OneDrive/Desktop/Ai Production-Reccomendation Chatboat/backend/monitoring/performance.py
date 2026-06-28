"""
backend/monitoring/performance.py
"""

import time
import logging
from functools import wraps

logger = logging.getLogger("monitoring.performance")

def track_time(step_name: str):
    """
    A decorator to measure and log the execution time of a function.
    Works for both synchronous and asynchronous functions.
    """
    def decorator(func):
        import asyncio
        if asyncio.iscoroutinefunction(func):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                logger.info("PERFORMANCE: [START] %s", step_name)
                start = time.perf_counter()
                try:
                    return await func(*args, **kwargs)
                finally:
                    duration = time.perf_counter() - start
                    logger.info("PERFORMANCE: [END] %s took %.4fs", step_name, duration)
            return async_wrapper
        else:
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                logger.info("PERFORMANCE: [START] %s", step_name)
                start = time.perf_counter()
                try:
                    return func(*args, **kwargs)
                finally:
                    duration = time.perf_counter() - start
                    logger.info("PERFORMANCE: [END] %s took %.4fs", step_name, duration)
            return sync_wrapper
    return decorator
