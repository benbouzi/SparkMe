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


def _login(client, username):
    register(client, username, "longpassword")
    client.post("/login", data={"username": username, "password": "longpassword"})


def test_user_cannot_read_another_users_session(client, monkeypatch):
    import src.main_flask as main_flask

    class FakeUser:
        def get_and_clear_messages(self):  # pragma: no cover - must not be reached
            raise AssertionError("other user's messages were read")

    class FakeSession:
        user = FakeUser()
        session_in_progress = True
        session_completed = False
        chat_history = []

    _login(client, "mallory")
    wrapper = main_flask.SessionWrapper("victim-token", FakeSession(), user_id="victim-id")
    monkeypatch.setitem(main_flask.active_sessions, "victim-token", wrapper)

    for url in ("/api/get-messages?session_token=victim-token",
                "/get_last_messages?session_token=victim-token",
                "/api/session-status?session_token=victim-token"):
        resp = client.get(url)
        assert resp.status_code == 400, url
        assert resp.get_json()["success"] is False

    resp = client.post("/api/end-session", json={"session_token": "victim-token"})
    assert resp.status_code == 400


def test_debug_route_disabled_by_default(client):
    _login(client, "alice")
    assert client.get("/api/debug-session?session_token=x").status_code == 404


def test_security_headers_and_no_wildcard_cors(client):
    resp = client.get("/login", headers={"Origin": "https://evil.example"})
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert "Access-Control-Allow-Origin" not in resp.headers


def test_production_requires_secret_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'app.db'}")
    monkeypatch.setenv("SPARKME_ENV", "production")
    monkeypatch.delenv("FLASK_SECRET_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("src.main_flask", None)
    with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
        importlib.import_module("src.main_flask")
    sys.modules.pop("src.main_flask", None)


def test_voice_upload_keeps_real_format(client):
    import io
    from werkzeug.datastructures import FileStorage
    import src.main_flask as main_flask

    for mimetype, suffix in (("audio/webm;codecs=opus", ".webm"), ("audio/mp4", ".mp4"), ("", ".webm")):
        f = FileStorage(stream=io.BytesIO(b"data"), filename="recording", content_type=mimetype)
        path = main_flask.save_audio_upload(f)
        try:
            assert path.suffix == suffix
        finally:
            path.unlink()


def test_consent_is_required_before_the_interview(client):
    _login(client, "alice")
    assert client.get("/").headers["Location"].endswith("/consent")
    assert client.post("/api/start-session").status_code == 403
    assert b"Information and consent" in client.get("/consent").data
    assert client.post("/consent", data={"accept": "yes"}).status_code == 302
    assert client.get("/").status_code == 200


def test_erasure_deletes_account_and_files(client, tmp_path):
    import src.main_flask as main_flask
    _login(client, "alice")
    client.post("/consent", data={"accept": "yes"})
    user_id = next(iter(main_flask.user_store.list_user_ids()))
    data_dir = tmp_path / "data" / user_id
    (data_dir / "x.txt").write_text("answer")

    export = client.get("/api/my-data/export")
    assert export.mimetype == "application/zip"

    resp = client.post("/api/my-data/delete", data={"confirm": "yes"})
    assert resp.status_code == 302
    assert not data_dir.exists()
    assert main_flask.user_store.get(user_id) is None
    assert client.post("/login", data={"username": "alice", "password": "longpassword"}).status_code == 200
