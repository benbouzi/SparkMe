"""Concurrent interview sessions must never write into each other's logs."""

import asyncio
import importlib
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest


@pytest.fixture
def modules(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGS_DIR", str(tmp_path))
    import src.utils.session_context as session_context
    import src.utils.logger.session_logger as session_logger
    session_context = importlib.reload(session_context)
    session_logger = importlib.reload(session_logger)
    return session_context, session_logger, tmp_path


def _new_context(session_context, session_logger, user_id):
    logger = session_logger.setup_logger(user_id, session_id=1)
    return session_context.register_session_context(
        session_context.SessionContext(user_id=user_id, session_id=1, logger=logger)
    )


def _log_lines(tmp_path, user_id):
    path = tmp_path / user_id / "execution_logs" / "session_1" / "execution_log.log"
    if not path.exists():
        return []
    return path.read_text().splitlines()


def _run_session_loop(session_context, session_logger, ctx, executor, n):
    """Mimic one web session: its own loop, LLM calls in a shared pool."""
    SessionLogger = session_logger.SessionLogger

    def blocking_llm_call(i):
        SessionLogger.log_to_file("execution_log", f"{ctx.user_id} executor {i}")

    async def main():
        session_context.bind_session_to_loop(ctx)
        loop = asyncio.get_running_loop()
        for i in range(n):
            SessionLogger.log_to_file("execution_log", f"{ctx.user_id} loop {i}")
            await loop.run_in_executor(
                executor, session_context.wrap_with_session_context(
                    lambda i=i: blocking_llm_call(i)))
            await asyncio.sleep(0)

    asyncio.run(main())


def test_concurrent_sessions_write_only_to_their_own_folder(modules):
    session_context, session_logger, tmp_path = modules
    users = [f"user_{i}" for i in range(4)]
    contexts = [_new_context(session_context, session_logger, u) for u in users]

    with ThreadPoolExecutor(max_workers=3) as shared_pool:
        threads = [
            threading.Thread(
                target=_run_session_loop,
                args=(session_context, session_logger, ctx, shared_pool, 25),
            )
            for ctx in contexts
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    for user in users:
        lines = _log_lines(tmp_path, user)
        assert len(lines) == 50
        assert all(f"{user} " in line for line in lines), lines


def test_callback_posted_from_another_thread_uses_the_loop_session(modules):
    """Flask posts user messages with loop.call_soon_threadsafe."""
    session_context, session_logger, tmp_path = modules
    a = _new_context(session_context, session_logger, "alice")
    b = _new_context(session_context, session_logger, "bob")

    loop = asyncio.new_event_loop()
    session_context.bind_session_to_loop(a, loop)
    done = threading.Event()

    def callback():
        session_logger.SessionLogger.log_to_file("execution_log", "from callback")
        done.set()

    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    # The "request thread" is currently working for bob.
    with session_context.use_session_context(b):
        loop.call_soon_threadsafe(
            lambda: (session_context.set_current_session_context(None), callback()))
    assert done.wait(5)
    loop.call_soon_threadsafe(loop.stop)
    t.join(5)

    assert any("from callback" in line for line in _log_lines(tmp_path, "alice"))
    assert _log_lines(tmp_path, "bob") == []


def test_no_session_does_not_write_into_any_user_folder(modules):
    session_context, session_logger, tmp_path = modules
    # Keep references: live sessions are tracked weakly.
    alice = _new_context(session_context, session_logger, "alice")
    bob = _new_context(session_context, session_logger, "bob")

    # Two live sessions and no binding: the message must not be guessed.
    session_logger.SessionLogger.log_to_file("execution_log", "orphan")

    assert _log_lines(tmp_path, "alice") == []
    assert _log_lines(tmp_path, "bob") == []
    del alice, bob


def test_single_session_terminal_mode_still_works(modules):
    session_context, session_logger, tmp_path = modules
    solo = _new_context(session_context, session_logger, "solo")  # noqa: F841

    session_logger.SessionLogger.log_to_file("execution_log", "hello")

    assert any("hello" in line for line in _log_lines(tmp_path, "solo"))


def test_pooled_thread_does_not_keep_previous_session(modules):
    session_context, session_logger, tmp_path = modules
    a = _new_context(session_context, session_logger, "alice")
    b = _new_context(session_context, session_logger, "bob")  # noqa: F841

    seen = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        with session_context.use_session_context(a):
            pool.submit(session_context.wrap_with_session_context(
                lambda: seen.append(session_context.get_current_session_context()))).result()
        pool.submit(lambda: seen.append(session_context.get_current_session_context())).result()

    assert seen == [a, None]
