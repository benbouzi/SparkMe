import hashlib
import json
import threading

import pytest

from src.web.user_store import (
    LoginRateLimiter,
    UserStore,
    UsernameTakenError,
)


@pytest.fixture
def store(tmp_path):
    return UserStore(f"sqlite:///{tmp_path / 'users.db'}")


def test_passwords_are_stored_with_bcrypt(store):
    account = store.create("alice", "correct horse battery")
    from src.web.user_store import UserRecord
    with store._session() as db:
        stored = db.get(UserRecord, account.id).password_hash
    assert stored.startswith("$2")
    assert "correct horse" not in stored


def test_authenticate(store):
    store.create("alice", "correct horse battery")
    assert store.authenticate("alice", "correct horse battery").username == "alice"
    assert store.authenticate("alice", "wrong") is None
    assert store.authenticate("nobody", "correct horse battery") is None


def test_duplicate_username_is_rejected(store):
    store.create("alice", "password-1")
    with pytest.raises(UsernameTakenError):
        store.create("alice", "password-2")


def test_concurrent_registrations_keep_every_account(store):
    errors = []

    def register(i):
        try:
            store.create(f"user{i}", "password-123")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=register, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert all(store.authenticate(f"user{i}", "password-123") for i in range(20))


def test_legacy_json_import_and_rehash_on_login(store, tmp_path):
    legacy = tmp_path / "users.json"
    legacy.write_text(json.dumps({
        "abc123": {
            "username": "bob",
            "password": hashlib.sha256(b"old-password").hexdigest(),
            "created_at": 1700000000.0,
        }
    }))
    assert store.import_legacy_json(str(legacy)) == 1
    assert store.import_legacy_json(str(legacy)) == 0  # idempotent

    account = store.authenticate("bob", "old-password")
    assert account.id == "abc123"

    from src.web.user_store import UserRecord
    with store._session() as db:
        assert db.get(UserRecord, "abc123").password_hash.startswith("$2")
    assert store.authenticate("bob", "old-password").id == "abc123"


def test_long_passwords_are_not_truncated(store):
    base = "x" * 72
    store.create("carol", base + "A")
    assert store.authenticate("carol", base + "B") is None


def test_rate_limiter_blocks_after_max_failures():
    limiter = LoginRateLimiter(max_failures=3, window_seconds=60)
    for _ in range(3):
        assert not limiter.is_blocked("k")
        limiter.record_failure("k")
    assert limiter.is_blocked("k")
    limiter.reset("k")
    assert not limiter.is_blocked("k")
