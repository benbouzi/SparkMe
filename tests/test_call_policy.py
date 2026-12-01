import json

import pytest

from src.utils.llm import call_policy


def test_retries_then_succeeds():
    calls, failures, sleeps = [], [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("429 rate limited")
        return "ok"

    result = call_policy.call_with_retries(
        flaky, on_failure=lambda a, e, d: failures.append(a), max_retries=4, sleep=sleeps.append)
    assert result == "ok"
    assert failures == [0, 1] and len(sleeps) == 2


def test_raises_last_error_after_max_retries():
    # The previous loop ended with `raise e`, a NameError in Python 3.
    def always_fails():
        raise TimeoutError("provider down")

    with pytest.raises(TimeoutError, match="provider down"):
        call_policy.call_with_retries(always_fails, on_failure=lambda *a: None,
                                      max_retries=2, sleep=lambda s: None)


def test_backoff_is_capped():
    assert all(0 <= call_policy.backoff_seconds(10, cap=5) <= 5 for _ in range(100))


def test_dedicated_pool_is_larger_than_default(monkeypatch):
    monkeypatch.setattr(call_policy, "_executor", None)
    monkeypatch.setenv("LLM_MAX_CONCURRENCY", "40")
    assert call_policy.llm_executor()._max_workers == 40


def test_metric_is_one_json_line(capsys):
    call_policy.emit_metric("llm_call", agent="Interviewer", ok=True, prompt_tokens=12)
    line = capsys.readouterr().out.strip()
    record = json.loads(line)
    assert record["event"] == "llm_call" and record["prompt_tokens"] == 12


def test_agent_call_retries_and_records_tokens(monkeypatch):
    from src.agents import base_agent
    from src.utils.llm.models.data import ModelResponse

    attempts = []

    def fake_invoke(engine, prompt):
        attempts.append(prompt)
        if len(attempts) == 1:
            raise RuntimeError("transient")
        r = ModelResponse("answer")
        r.response_metadata = {"token_usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
        return r

    monkeypatch.setattr(base_agent, "invoke_engine", fake_invoke)
    monkeypatch.setattr(call_policy.time, "sleep", lambda s: None)
    monkeypatch.setenv("LLM_RETRY_MAX_SECONDS", "0")

    agent = base_agent.BaseAgent.__new__(base_agent.BaseAgent)
    agent.name = "Interviewer"
    agent.engine = object()
    assert agent._call_engine("question?") == "answer"
    assert len(attempts) == 2
