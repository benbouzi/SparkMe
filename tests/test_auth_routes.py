"""End-to-end checks of /register and /login on the Flask app."""

import importlib
import sys

import pytest


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'app.db'}")
    monkeypatch.setenv("REGISTRATION_INVITE_CODE", "study-2026")
    monkeypatch.setenv("LOGIN_MAX_FAILURES", "3")
    monkeypatch.chdir(tmp_path)
    pytest.importorskip("flask_login")
    sys.modules.pop("src.main_flask", None)
    try:
        main_flask = importlib.import_module("src.main_flask")
    except Exception as exc:  # optional speech deps missing, etc.
        pytest.skip(f"Flask app cannot be imported here: {exc}")
    main_flask.app.config.update(TESTING=True)
    return main_flask.app.test_client()


def register(client, username, password, invite="study-2026"):
    return client.post("/register", data={
        "username": username, "password": password, "invite_code": invite})


def test_register_requires_invitation_code(client):
    assert b"Invalid invitation code" in register(client, "alice", "longpassword", "nope").data
    assert register(client, "alice", "longpassword").status_code == 302


def test_short_password_is_rejected(client):
    assert b"at least 8" in register(client, "alice", "short").data


def test_login_and_open_redirect_protection(client):
    register(client, "alice", "longpassword")
    resp = client.post("/login?next=https://evil.example/", data={
        "username": "alice", "password": "longpassword"})
    assert resp.status_code == 302
    assert "evil.example" not in resp.headers["Location"]


def test_login_lockout_after_failures(client):
    register(client, "alice", "longpassword")
    for _ in range(3):
        client.post("/login", data={"username": "alice", "password": "wrong"})
    resp = client.post("/login", data={"username": "alice", "password": "longpassword"})
    assert resp.status_code == 429
