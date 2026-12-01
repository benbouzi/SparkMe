import io
import os
import time
import zipfile

import pytest

from src.web import gdpr
from src.web.user_store import UserStore


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    store = UserStore(f"sqlite:///{tmp_path / 'u.db'}")
    return store, tmp_path


def _files(tmp_path, user_id, mtime=None):
    for root in ("logs", "data"):
        d = tmp_path / root / user_id / "sub"
        d.mkdir(parents=True)
        f = d / "notes.txt"
        f.write_text(f"{root} of {user_id}")
        if mtime:
            os.utime(f, (mtime, mtime))
            os.utime(d, (mtime, mtime))
            os.utime(d.parent, (mtime, mtime))


def test_export_contains_all_files(env):
    store, tmp_path = env
    _files(tmp_path, "u1")
    data = gdpr.export_user_data("u1", {"user_id": "u1"})
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert set(names) == {"account.json", "logs/sub/notes.txt", "data/sub/notes.txt"}


def test_invalid_user_id_is_rejected(env):
    with pytest.raises(ValueError):
        gdpr.delete_user_files("../etc")


def test_purge_only_inactive_and_not_running(env):
    store, tmp_path = env
    old = time.time() - 400 * 86400
    a = store.create("old", "password-1")
    b = store.create("recent", "password-1")
    c = store.create("old-but-active", "password-1")
    _files(tmp_path, a.id, mtime=old)
    _files(tmp_path, b.id)
    _files(tmp_path, c.id, mtime=old)
    from src.web.user_store import UserRecord
    with store._session() as db:
        for uid in (a.id, c.id):
            db.get(UserRecord, uid).created_at = old
        db.commit()

    purged = gdpr.purge_expired(store, 365, active_user_ids={c.id})

    assert purged == [a.id]
    assert store.get(a.id) is None and not (tmp_path / "logs" / a.id).exists()
    assert store.get(b.id) and store.get(c.id)


def test_consent_records(env):
    store, _ = env
    u = store.create("alice", "password-1")
    assert store.consent_accepted_at(u.id, "v1") is None
    store.record_consent(u.id, "v1")
    assert store.consent_accepted_at(u.id, "v1")
    assert store.consent_accepted_at(u.id, "v2") is None  # new text: ask again
    store.delete(u.id)
    assert store.consent_accepted_at(u.id, "v1") is None
