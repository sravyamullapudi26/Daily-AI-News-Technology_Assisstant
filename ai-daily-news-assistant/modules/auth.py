"""Local MVP authentication with PBKDF2 password hashes."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import uuid
from datetime import datetime, timezone

from modules.storage import read_json, write_json

MIN_PASSWORD_LENGTH = 8
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310_000)
    return "pbkdf2_sha256$310000$%s$%s" % (
        base64.b64encode(salt).decode(), base64.b64encode(digest).decode()
    )


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt_text, expected_text = encoded.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        derived = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), base64.b64decode(salt_text), int(iterations)
        )
        return hmac.compare_digest(derived, base64.b64decode(expected_text))
    except (ValueError, TypeError):
        return False


def register_user(name: str, email: str, password: str, profession: str, interests: list[str]) -> dict:
    name, email, profession = name.strip(), email.strip().lower(), profession.strip()
    if not name or not profession:
        raise ValueError("Name and profession are required.")
    if not EMAIL_PATTERN.match(email):
        raise ValueError("Enter a valid email address.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if not interests:
        raise ValueError("Choose at least one interest.")

    users = read_json("users.json", [])
    if any(user["email"] == email for user in users):
        raise ValueError("An account already exists for this email.")
    user = {
        "id": str(uuid.uuid4()), "name": name, "email": email,
        "password_hash": _hash_password(password), "profession": profession,
        "interests": interests, "created_at": datetime.now(timezone.utc).isoformat(),
    }
    users.append(user)
    write_json("users.json", users)
    return public_user(user)


def authenticate(email: str, password: str) -> dict | None:
    email = email.strip().lower()
    for user in read_json("users.json", []):
        if user["email"] == email and _verify_password(password, user["password_hash"]):
            return public_user(user)
    return None


def get_user(user_id: str) -> dict | None:
    return next((public_user(user) for user in read_json("users.json", []) if user["id"] == user_id), None)


def update_user(user_id: str, name: str, profession: str, interests: list[str]) -> dict:
    users = read_json("users.json", [])
    for user in users:
        if user["id"] == user_id:
            user.update({"name": name.strip(), "profession": profession.strip(), "interests": interests})
            write_json("users.json", users)
            return public_user(user)
    raise ValueError("User not found.")


def public_user(user: dict) -> dict:
    return {key: value for key, value in user.items() if key != "password_hash"}

