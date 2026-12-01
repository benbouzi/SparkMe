"""How LLM calls are executed: thread pool, retries, metrics.

- LLM calls are blocking. They used to run in asyncio's default executor,
  which holds min(32, CPUs + 4) threads (6 on a 2-vCPU Cloud Run instance)
  shared by every interview: a few concurrent interviews were enough to
  queue each other's calls. They now run in a dedicated pool of
  LLM_MAX_CONCURRENCY threads (default 32), which is also the cap on
  simultaneous requests sent to the provider.
- Failed calls are retried LLM_MAX_RETRIES times (default 4) with
  exponential backoff and jitter, capped at LLM_RETRY_MAX_SECONDS.
- Every call emits one JSON line on stdout (`"event": "llm_call"`) with the
  agent, model, latency, tokens and outcome. On Cloud Run these lines land
  in Cloud Logging, where log-based metrics and alerts can be built on
  them (cost per day, error rate, latency).
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, TypeVar

T = TypeVar("T")

_executor: Optional[ThreadPoolExecutor] = None
_executor_lock = threading.Lock()


def llm_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=int(os.getenv("LLM_MAX_CONCURRENCY", "32")),
                thread_name_prefix="llm-call",
            )
        return _executor


def backoff_seconds(attempt: int, base: float = 1.0, cap: Optional[float] = None) -> float:
    """Full-jitter exponential backoff: random in [0, min(cap, base * 2^attempt)]."""
    cap = cap if cap is not None else float(os.getenv("LLM_RETRY_MAX_SECONDS", "20"))
    return random.uniform(0, min(cap, base * (2 ** attempt)))


def emit_metric(event: str, **fields) -> None:
    if os.getenv("LLM_METRICS_LOG", "true").lower() in ("0", "false", "no", "off"):
        return
    record = {"event": event, "ts": round(time.time(), 3), **fields}
    try:
        sys.stdout.write(json.dumps(record, default=str) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def call_with_retries(fn: Callable[[], T], *, on_failure: Callable[[int, Exception, float], None],
                      max_retries: Optional[int] = None,
                      sleep: Callable[[float], None] = time.sleep) -> T:
    """Run ``fn``; on exception call ``on_failure(attempt, exc, delay)``,
    wait ``delay`` and try again. Re-raises the last exception."""
    retries = int(os.getenv("LLM_MAX_RETRIES", "4")) if max_retries is None else max_retries
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:  # provider errors are not typed uniformly
            last_exc = exc
            if attempt == retries:
                break
            delay = backoff_seconds(attempt)
            on_failure(attempt, exc, delay)
            sleep(delay)
    assert last_exc is not None
    raise last_exc
