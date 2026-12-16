"""Thread helpers with free-threading support detection.

This module provides utilities that automatically use true parallelism
on free-threaded Python builds (3.13+ with GIL disabled) and fall back
to sequential or I/O-only concurrent execution on standard builds.
"""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import os
import sys
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Iterable
    from concurrent.futures import Future


# Detect free-threading support once at import time
# sys._is_gil_enabled() returns False when GIL is disabled (free-threaded mode)
FREE_THREADED = getattr(sys, "_is_gil_enabled", lambda: True)() is False
# Minimum items threshold for parallelization to overcome thread pool overhead
# Based on benchmarks: thread pool setup costs ~50-100ms, so only parallelize
# when the sequential work would take longer than that
MIN_ITEMS_FOR_PARALLEL = 10
# Worker threads of parallel_imap unless told otherwise (16 were no faster than 8)
IMAP_WORKERS = 8


def parallel_map[T, R](
    func: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: int | None = None,
    min_items: int = MIN_ITEMS_FOR_PARALLEL,
) -> list[R]:
    """Map function over items, parallelizing on free-threaded builds.

    On free-threaded Python (3.13+ with GIL disabled), uses ThreadPoolExecutor
    for true parallel execution. On standard builds, executes sequentially
    to avoid threading overhead.

    Note: Only use for CPU-bound work (e.g., Pydantic validation, parsing).
    For I/O-bound work, the thread pool overhead exceeds the benefit.

    Args:
        func: Function to apply to each item
        items: Iterable of items to process
        max_workers: Maximum worker threads (only used on free-threaded builds)
        min_items: Minimum items to trigger parallelization (default: 10)

    Returns:
        List of results in same order as input items
    """
    items_list = list(items)

    # Skip parallelization for small workloads (overhead exceeds benefit)
    if not FREE_THREADED or len(items_list) < min_items:
        return [func(item) for item in items_list]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(func, items_list))


def parallel_imap[T, R](
    func: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: int | None = None,
    ahead: int | None = None,
) -> Generator[R]:
    """Lazy parallel_map: the results in input order, computed a few items ahead.

    On free-threaded Python the next ``ahead`` items are computed in threads while the
    caller uses a result: at most that many results wait to be used, so memory stays
    bounded and a caller that stops early wastes little. Closing the iterator (or
    dropping it) cancels the calls that haven't started. On standard builds each item is
    computed when its result is asked for.

    Like parallel_map, only for CPU-bound work. Measured on free-threaded 3.14 (16 cores),
    parsing 672 JSONL transcripts (277 MB, two of them 17 MB): 2.7s in one thread, 1.0s
    with the defaults, 0.9s with 64 ahead, 0.65s with all of them ahead. The results wait
    for the slowest item before them, so a larger ``ahead`` buys little for its memory.

    Args:
        func: Function to apply to each item
        items: Iterable of items to process
        max_workers: Maximum worker threads (default: 8, at most the CPUs available)
        ahead: How many items to compute ahead of the caller (default: twice the workers)

    Returns:
        Iterator of results in same order as input items
    """
    if not FREE_THREADED:
        yield from map(func, items)
        return
    workers = max_workers or min(IMAP_WORKERS, os.process_cpu_count() or 1)
    ahead = ahead or 2 * workers
    executor = ThreadPoolExecutor(max_workers=workers)
    pending: deque[Future[R]] = deque()
    try:
        for item in items:
            pending.append(executor.submit(func, item))
            if len(pending) >= ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def parallel_starmap[R](
    func: Callable[..., R],
    items: Iterable[tuple[object, ...]],
    *,
    max_workers: int | None = None,
) -> list[R]:
    """Like parallel_map but unpacks arguments from tuples.

    Args:
        func: Function to apply to each unpacked tuple
        items: Iterable of argument tuples
        max_workers: Maximum worker threads (only used on free-threaded builds)

    Returns:
        List of results in same order as input items
    """
    if FREE_THREADED:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(lambda args: func(*args), items))
    return [func(*args) for args in items]


async def async_parallel_map[T, R](
    func: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: int | None = None,
) -> list[R]:
    """Async version of parallel_map using run_in_executor.

    On free-threaded builds, uses a ThreadPoolExecutor for true parallelism.
    On standard builds, still uses executor but parallelism is limited by GIL.

    For I/O-bound work on standard builds, consider using asyncio.gather()
    with async functions instead.

    Args:
        func: Sync function to apply to each item
        items: Iterable of items to process
        max_workers: Maximum worker threads

    Returns:
        List of results in same order as input items
    """
    loop = asyncio.get_running_loop()
    items_list = list(items)

    if FREE_THREADED:
        # True parallelism available
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [loop.run_in_executor(executor, func, item) for item in items_list]
            return list(await asyncio.gather(*futures))
    # GIL limits parallelism, but still useful for releasing control
    # Use default executor to avoid overhead of creating new one
    futures = [loop.run_in_executor(None, func, item) for item in items_list]
    return list(await asyncio.gather(*futures))


async def gather_with_concurrency[T](
    coros: Iterable[Awaitable[T]],
    *,
    limit: int | None = None,
) -> list[T]:
    """Run awaitables with optional concurrency limit.

    Unlike parallel_map, this is for async/await code (I/O-bound work)
    and works the same regardless of free-threading support.

    Args:
        coros: Iterable of awaitables to execute
        limit: Maximum concurrent tasks (None = unlimited)

    Returns:
        List of results in same order as input
    """
    coros_list = list(coros)

    if limit is None or limit <= 0:
        return list(await asyncio.gather(*coros_list))

    semaphore = asyncio.Semaphore(limit)

    async def limited(coro: Awaitable[T]) -> T:
        async with semaphore:
            return await coro

    return list(await asyncio.gather(*[limited(c) for c in coros_list]))


def run_in_thread[**P, R](
    func: Callable[P, R],
) -> Callable[P, Awaitable[R]]:
    """Decorator to run a sync function in a thread pool.

    Useful for wrapping blocking I/O operations for use in async code.

    Args:
        func: Synchronous function to wrap

    Returns:
        Async function that runs the original in a thread
    """

    @wraps(func)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: func(*args, **kwargs))

    return wrapper


__all__ = [
    "FREE_THREADED",
    "async_parallel_map",
    "gather_with_concurrency",
    "parallel_map",
    "parallel_starmap",
    "run_in_thread",
]
