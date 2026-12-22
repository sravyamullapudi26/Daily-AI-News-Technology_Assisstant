"""Small, defensive JSON repository used by the local MVP."""
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock
import time
from typing import Any
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
_write_lock = Lock()


def _safe_path(filename: str) -> Path:
    """Enforce strict containment within DATA_DIR to block path traversal."""
    if not filename or not isinstance(filename, str):
        raise ValueError("Invalid filename.")
    if ".." in filename or filename.startswith(("/", "\\")):
        raise ValueError(f"Access denied: path traversal detected for '{filename}'")
    path = (DATA_DIR / filename).resolve()
    data_dir_resolved = DATA_DIR.resolve()
    try:
        path.relative_to(data_dir_resolved)
    except ValueError:
        raise ValueError(f"Access denied: path traversal detected for '{filename}'")
    return path


def ensure_data_files() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    defaults = {
        "users.json": [], "articles.json": [], "preferences.json": [],
        "notifications.json": [], "chat_history.json": [], "bookmarks.json": [],
        "ingestion_log.json": [],
    }
    for filename, value in defaults.items():
        path = _safe_path(filename)
        if not path.exists() or path.stat().st_size == 0:
            write_json(filename, value)
        else:
            try:
                with path.open("r", encoding="utf-8") as f:
                    json.load(f)
            except (json.JSONDecodeError, OSError):
                backup = path.with_suffix(".corrupt.bak")
                try:
                    path.replace(backup)
                except Exception:
                    pass
                write_json(filename, value)


def read_json(filename: str, default: Any) -> Any:
    ensure_parent()
    try:
        path = _safe_path(filename)
    except ValueError:
        return default
    if not path.exists():
        return default
    for attempt in range(5):
        try:
            with path.open("r", encoding="utf-8") as file:
                return json.load(file)
        except (json.JSONDecodeError, OSError):
            if attempt == 4:
                return default
            time.sleep(0.003 * (attempt + 1))
    return default


def write_json(filename: str, payload: Any) -> None:
    ensure_parent()
    path = _safe_path(filename)
    temporary = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
    with _write_lock:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.005 * (attempt + 1))


def ensure_parent() -> None:
    DATA_DIR.mkdir(exist_ok=True)

