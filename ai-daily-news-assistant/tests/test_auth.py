import json
from pathlib import Path

import modules.auth as auth


def test_register_and_authenticate(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "read_json", lambda *_: [])
    saved = []
    monkeypatch.setattr(auth, "write_json", lambda _, value: saved.extend(value))
    created = auth.register_user("Sravya", "sravya@example.com", "safe-password", "Student", ["Machine Learning"])
    assert created["email"] == "sravya@example.com"
    monkeypatch.setattr(auth, "read_json", lambda *_: saved)
    assert auth.authenticate("sravya@example.com", "safe-password")["id"] == created["id"]
    assert auth.authenticate("sravya@example.com", "wrong") is None

