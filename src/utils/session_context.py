"""Per-session context shared by the loggers, the token tracker and the agents.

Before this module, the current session logger, evaluation logger and token
tracker were class-level globals. When several interviews ran in the same
process (the Flask web server), each new session overwrote them, so the logs,
notes and token counts of one participant could be written into the folder of
another participant.

The current session is now resolved, in order, from:

1. a ``ContextVar`` (set by ``use_session_context`` and inherited by asyncio
   tasks and by functions wrapped with ``wrap_with_session_context``);
2. the event loop that is currently running, when a session bound itself to
   it with ``bind_session_to_loop`` (each web session runs its own loop);
3. the only live session, when exactly one exists (terminal mode).

When none of these applies, ``get_current_session_context`` returns ``None``
and callers must not write into any participant's folder.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional, TypeVar

T = TypeVar("T")


@dataclass(eq=False)
class SessionContext:
    """Objects that belong to a single interview session."""

    user_id: str
    session_id: Any
    logger: Any = None
    evaluation_logger: Any = None
    token_tracker: Any = None
    current_turn: int = 0
    extras: dict = field(default_factory=dict)


_current: contextvars.ContextVar[Optional[SessionContext]] = contextvars.ContextVar(
    "sparkme_session_context", default=None
)
_lock = threading.Lock()
_by_loop: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, SessionContext]" = (
    weakref.WeakKeyDictionary()
)
_live: "weakref.WeakSet[SessionContext]" = weakref.WeakSet()


def register_session_context(ctx: SessionContext) -> SessionContext:
    """Record a newly created session (used for the single-session fallback)."""
    with _lock:
        _live.add(ctx)
    return ctx


def unregister_session_context(ctx: SessionContext) -> None:
    with _lock:
        _live.discard(ctx)
        for loop, bound in list(_by_loop.items()):
            if bound is ctx:
                del _by_loop[loop]


def bind_session_to_loop(ctx: SessionContext,
                         loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
    """Make every callback running on ``loop`` resolve to ``ctx``."""
    loop = loop or asyncio.get_running_loop()
    with _lock:
        _by_loop[loop] = ctx


def get_current_session_context() -> Optional[SessionContext]:
    ctx = _current.get()
    if ctx is not None:
        return ctx

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:
        with _lock:
            ctx = _by_loop.get(loop)
        if ctx is not None:
            return ctx

    with _lock:
        live = list(_live)
    if len(live) == 1:
        return live[0]
    return None


def set_current_session_context(ctx: Optional[SessionContext]) -> contextvars.Token:
    return _current.set(ctx)


def reset_current_session_context(token: contextvars.Token) -> None:
    _current.reset(token)


@contextmanager
def use_session_context(ctx: Optional[SessionContext]) -> Iterator[None]:
    """Run a block of code as part of ``ctx``."""
    token = _current.set(ctx)
    try:
        yield
    finally:
        _current.reset(token)


def wrap_with_session_context(fn: Callable[..., T]) -> Callable[..., T]:
    """Capture the current session now and restore it when ``fn`` runs.

    Use it for work handed to another thread, for example with
    ``loop.run_in_executor``: executor threads do not inherit context
    variables and are shared between sessions.
    """
    ctx = get_current_session_context()

    def _runner(*args: Any, **kwargs: Any) -> T:
        def _call() -> T:
            _current.set(ctx)
            return fn(*args, **kwargs)
        # A fresh copy keeps the value from leaking into the next job
        # executed by the same pooled thread.
        return contextvars.copy_context().run(_call)

    return _runner
