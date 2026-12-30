"""Production Decorators: async_retry_with_backoff, log_execution_latency, ttl_cache (PRD 6.2)."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
import functools
import inspect
import logging
import random
import time
from typing import Any, ParamSpec, TypeVar

import httpx

logger = logging.getLogger("orderpulse.decorators")

P = ParamSpec("P")
R = TypeVar("R")


def async_retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 0.5,
    jitter: bool = True,
    retry_on: tuple[type[Exception], ...] = (httpx.HTTPError, asyncio.TimeoutError),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Retry async calls with exponential backoff and optional jitter (PRD Sec 6.3)."""

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except retry_on:
                    if attempt == max_attempts:
                        raise
                    delay = base_delay * (2 ** (attempt - 1))
                    await asyncio.sleep(delay + (random.random() * delay if jitter else 0.0))
            raise RuntimeError("unreachable")

        return wrapper

    return decorator


def log_execution_latency(fn: Callable[P, R]) -> Callable[P, R]:
    """Log wall-clock execution latency for both sync and async functions."""
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            t0 = time.perf_counter_ns()
            res = await fn(*args, **kwargs)
            ms = (time.perf_counter_ns() - t0) / 1e6
            logger.info("%s completed in %.2f ms", fn.__name__, ms)
            return res

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        t0 = time.perf_counter_ns()
        res = fn(*args, **kwargs)
        ms = (time.perf_counter_ns() - t0) / 1e6
        logger.info("%s completed in %.2f ms", fn.__name__, ms)
        return res

    return sync_wrapper


def ttl_cache(ttl_seconds: float = 300.0, maxsize: int = 512) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """TTL-aware LRU cache preserving function signature and exposing cache_info()."""

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        cache: OrderedDict[tuple[Any, ...], tuple[float, R]] = OrderedDict()
        stats = {"hits": 0, "misses": 0}

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = (args, tuple(sorted(kwargs.items())))
            now = time.monotonic()
            if key in cache:
                ts, val = cache[key]
                if (now - ts) <= ttl_seconds:
                    cache.move_to_end(key)
                    stats["hits"] += 1
                    return val
                del cache[key]
            stats["misses"] += 1
            val = fn(*args, **kwargs)
            cache[key] = (now, val)
            if len(cache) > maxsize:
                cache.popitem(last=False)
            return val

        wrapper.cache_info = lambda: {**stats, "currsize": len(cache)}  # type: ignore[attr-defined]
        wrapper.cache_clear = cache.clear  # type: ignore[attr-defined]
        return wrapper

    return decorator