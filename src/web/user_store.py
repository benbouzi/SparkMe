"""User accounts stored in a SQL database, with bcrypt password hashes.

Replaces the former ``users.json`` file, which was rewritten in full on every
registration (concurrent writes could drop accounts) and stored unsalted
SHA-256 hashes.

Configuration:
    DATABASE_URL  SQLAlchemy URL. Defaults to a SQLite file in DATA_DIR for
                  local runs; use PostgreSQL in production, for example
                  ``postgresql+psycopg2://user:password@host/dbname``.

Accounts from an existing ``users.json`` are imported once, on first start.
Their SHA-256 hashes are replaced by bcrypt hashes the next time each user
logs in successfully.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Optional

import bcrypt
from sqlalchemy import Column, Float, String, create_engine, delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()

# bcrypt only uses the first 72 bytes of a password.
_BCRYPT_MAX_BYTES = 72
_LEGACY_SHA256_LEN = 64


class UserRecord(Base):
    __tablename__ = "users"

    id = Column(String(64), primary_key=True)
    username = Column(String(150), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(Float, nullable=False)


class ConsentRecord(Base):
    """Participant's agreement to the information notice (GDPR art. 6/7)."""
    __tablename__ = "consents"

    user_id = Column(String(64), primary_key=True)
    version = Column(String(64), primary_key=True)
    accepted_at = Column(Float, nullable=False)


@dataclass(frozen=True)
class UserAccount:
    id: str
    username: str


class UsernameTakenError(ValueError):
    pass


def hash_password(password: str) -> str:
    return bcrypt.hashpw(_password_bytes(password), bcrypt.gensalt()).decode("ascii")


def _password_bytes(password: str) -> bytes:
    data = password.encode("utf-8")
    if len(data) > _BCRYPT_MAX_BYTES:
        # Pre-hash long passwords so that no part of them is silently ignored.
        data = hashlib.sha256(data).hexdigest().encode("ascii")
    return data


def _is_legacy_hash(stored: str) -> bool:
    return len(stored) == _LEGACY_SHA256_LEN and all(
        c in "0123456789abcdef" for c in stored)


def verify_password(password: str, stored: str) -> bool:
    if _is_legacy_hash(stored):
        candidate = hashlib.sha256(password.encode("utf-8")).hexdigest()
        return hmac.compare_digest(candidate, stored)
    try:
        return bcrypt.checkpw(_password_bytes(password), stored.encode("ascii"))
    except ValueError:
        return False


# A valid hash to compare against when the username does not exist, so that
# a login attempt takes the same time whether or not the account exists.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def default_database_url() -> str:
    data_dir = os.getenv("DATA_DIR", "data")
    os.makedirs(data_dir, exist_ok=True)
    return "sqlite:///" + os.path.abspath(os.path.join(data_dir, "interview_app.db"))


class UserStore:
    def __init__(self, database_url: Optional[str] = None):
        url = database_url or os.getenv("DATABASE_URL") or default_database_url()
        kwargs = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self.engine = create_engine(url, **kwargs)
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(bind=self.engine, expire_on_commit=False)

    # -- queries ---------------------------------------------------------

    def get(self, user_id: str) -> Optional[UserAccount]:
        with self._session() as db:
            row = db.get(UserRecord, user_id)
            return UserAccount(row.id, row.username) if row else None

    def _get_by_username(self, db, username: str) -> Optional[UserRecord]:
        return db.execute(
            select(UserRecord).where(UserRecord.username == username)
        ).scalar_one_or_none()

    # -- commands --------------------------------------------------------

    def create(self, username: str, password: str) -> UserAccount:
        record = UserRecord(
            id=secrets.token_urlsafe(16),
            username=username,
            password_hash=hash_password(password),
            created_at=time.time(),
        )
        with self._session() as db:
            db.add(record)
            try:
                db.commit()
            except IntegrityError as exc:
                db.rollback()
                raise UsernameTakenError(username) from exc
        return UserAccount(record.id, record.username)

    def authenticate(self, username: str, password: str) -> Optional[UserAccount]:
        with self._session() as db:
            row = self._get_by_username(db, username)
            if row is None:
                verify_password(password, _DUMMY_HASH)
                return None
            if not verify_password(password, row.password_hash):
                return None
            if _is_legacy_hash(row.password_hash):
                row.password_hash = hash_password(password)
                db.commit()
            return UserAccount(row.id, row.username)

    def list_user_ids(self) -> list:
        with self._session() as db:
            return [row[0] for row in db.execute(select(UserRecord.id)).all()]

    def created_at(self, user_id: str) -> Optional[float]:
        with self._session() as db:
            row = db.get(UserRecord, user_id)
            return row.created_at if row else None

    def delete(self, user_id: str) -> None:
        """Delete the account and its consent records."""
        with self._session() as db:
            db.execute(delete(ConsentRecord).where(ConsentRecord.user_id == user_id))
            db.execute(delete(UserRecord).where(UserRecord.id == user_id))
            db.commit()

    # -- consent -----------------------------------------------------------

    def record_consent(self, user_id: str, version: str) -> None:
        with self._session() as db:
            if db.get(ConsentRecord, (user_id, version)) is None:
                db.add(ConsentRecord(user_id=user_id, version=version,
                                     accepted_at=time.time()))
                db.commit()

    def consent_accepted_at(self, user_id: str, version: str) -> Optional[float]:
        with self._session() as db:
            row = db.get(ConsentRecord, (user_id, version))
            return row.accepted_at if row else None

    def withdraw_consent(self, user_id: str) -> None:
        with self._session() as db:
            db.execute(delete(ConsentRecord).where(ConsentRecord.user_id == user_id))
            db.commit()

    def import_legacy_json(self, path: str) -> int:
        """Import accounts from the former users.json file (idempotent)."""
        if not os.path.exists(path):
            return 0
        with open(path, "r") as f:
            try:
                users = json.load(f)
            except json.JSONDecodeError:
                return 0
        imported = 0
        with self._session() as db:
            for user_id, data in users.items():
                if db.get(UserRecord, user_id) is not None:
                    continue
                if self._get_by_username(db, data["username"]) is not None:
                    continue
                db.add(UserRecord(
                    id=user_id,
                    username=data["username"],
                    password_hash=data["password"],
                    created_at=float(data.get("created_at", time.time())),
                ))
                imported += 1
            db.commit()
        return imported


class LoginRateLimiter:
    """Blocks a client after repeated failed logins (in memory, per instance).

    Enough for a single-instance deployment. With several instances, move the
    counters to a shared store such as Redis.
    """

    def __init__(self, max_failures: int = 5, window_seconds: float = 900):
        self.max_failures = max_failures
        self.window = window_seconds
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> list[float]:
        times = [t for t in self._failures.get(key, []) if now - t < self.window]
        if times:
            self._failures[key] = times
        else:
            self._failures.pop(key, None)
        return times

    def is_blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._recent(key, time.time())) >= self.max_failures

    def record_failure(self, key: str) -> None:
        with self._lock:
            now = time.time()
            self._failures[key] = self._recent(key, now) + [now]

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
