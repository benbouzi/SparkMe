"""Participants' data rights and retention (GDPR).

Personal data of a participant lives in three places:
    LOGS_DIR/<user_id>/   execution logs, evaluations, token usage
    DATA_DIR/<user_id>/   memory bank, question bank, session agenda, audio
    the user database     account and consent records

This module exports and erases all of it, and purges accounts whose last
activity is older than the retention period (DATA_RETENTION_DAYS).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional

CONSENT_VERSION_DEFAULT = "v1"


def _user_dirs(user_id: str) -> List[Path]:
    if not user_id or "/" in user_id or "\\" in user_id or user_id in (".", ".."):
        raise ValueError("Invalid user id")
    roots = [os.getenv("LOGS_DIR", "logs"), os.getenv("DATA_DIR", "data")]
    return [Path(root) / user_id for root in roots]


def _iter_files(directory: Path) -> Iterable[Path]:
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                yield path


def export_user_data(user_id: str, account: Optional[dict] = None) -> bytes:
    """Return a ZIP archive of everything stored about the participant."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("account.json", json.dumps(account or {"user_id": user_id},
                                                    indent=2, ensure_ascii=False))
        for label, directory in zip(("logs", "data"), _user_dirs(user_id)):
            for path in _iter_files(directory):
                archive.write(path, f"{label}/{path.relative_to(directory)}")
    return buffer.getvalue()


def delete_user_files(user_id: str) -> None:
    for directory in _user_dirs(user_id):
        shutil.rmtree(directory, ignore_errors=True)


def last_activity(user_id: str, created_at: Optional[float] = None) -> float:
    """Most recent modification time of the participant's files."""
    latest = created_at or 0.0
    for directory in _user_dirs(user_id):
        for path in _iter_files(directory):
            latest = max(latest, path.stat().st_mtime)
        if directory.exists():
            latest = max(latest, directory.stat().st_mtime)
    return latest


def purge_expired(user_store, retention_days: float, active_user_ids=(),
                  now: Optional[float] = None) -> List[str]:
    """Erase participants inactive for more than ``retention_days``.

    Participants with an interview in progress are never purged.
    Returns the ids that were erased.
    """
    now = now or time.time()
    cutoff = now - retention_days * 86400
    active = set(active_user_ids)
    purged = []
    for user_id in user_store.list_user_ids():
        if user_id in active:
            continue
        if last_activity(user_id, user_store.created_at(user_id)) < cutoff:
            delete_user_files(user_id)
            user_store.delete(user_id)
            purged.append(user_id)
    return purged
