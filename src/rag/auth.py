"""SQLite user authentication and signed session management for per-user RAG workspaces."""

import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
from typing import Optional


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PBKDF2_ITERATIONS = 200_000
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days


@dataclass
class UserProfile:
    """Authenticated user profile record."""

    user_id: str
    name: str
    email: str
    created_at: int

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "name": self.name,
            "email": self.email,
            "created_at": self.created_at,
        }


def _load_or_create_secret(storage_dir: Path) -> bytes:
    env_secret = os.getenv("AUTH_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    storage_dir.mkdir(parents=True, exist_ok=True)
    secret_file = storage_dir / ".auth_secret"
    if secret_file.exists():
        return secret_file.read_text(encoding="utf-8").strip().encode("utf-8")
    generated = secrets.token_urlsafe(48)
    secret_file.write_text(generated, encoding="utf-8")
    return generated.encode("utf-8")


def _hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt_bytes = salt or secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        PBKDF2_ITERATIONS,
    )
    return f"{salt_bytes.hex()}:{derived.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, hash_hex = stored_hash.split(":", 1)
        salt_bytes = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except ValueError:
        return False
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        PBKDF2_ITERATIONS,
    )
    return hmac.compare_digest(derived, expected)


class AuthManager:
    """Manages user registration, credential verification, and HMAC-signed session tokens."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_dir / "users.db"
        self._secret = _load_or_create_secret(self.storage_dir)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def signup(self, name: str, email: str, password: str) -> UserProfile:
        clean_name = name.strip()
        clean_email = email.strip().lower()
        if len(clean_name) < 2:
            raise ValueError("Name must be at least 2 characters.")
        if not EMAIL_RE.match(clean_email):
            raise ValueError("Please enter a valid email address.")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters.")

        user_id = f"usr_{secrets.token_hex(8)}"
        now = int(time.time())
        pw_hash = _hash_password(password)

        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO users (user_id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (user_id, clean_name, clean_email, pw_hash, now),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError("An account with this email already exists.") from exc

        return UserProfile(user_id=user_id, name=clean_name, email=clean_email, created_at=now)

    def authenticate(self, email: str, password: str) -> UserProfile:
        clean_email = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, name, email, password_hash, created_at FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            raise ValueError("Invalid email or password.")
        return UserProfile(
            user_id=row["user_id"],
            name=row["name"],
            email=row["email"],
            created_at=int(row["created_at"]),
        )

    def get_user(self, user_id: str) -> Optional[UserProfile]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, name, email, created_at FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if not row:
            return None
        return UserProfile(
            user_id=row["user_id"],
            name=row["name"],
            email=row["email"],
            created_at=int(row["created_at"]),
        )

    def get_or_create_demo_user(self) -> UserProfile:
        demo_email = "demo@folioqa.local"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, name, email, created_at FROM users WHERE email = ?",
                (demo_email,),
            ).fetchone()
        if row:
            return UserProfile(
                user_id=row["user_id"],
                name=row["name"],
                email=row["email"],
                created_at=int(row["created_at"]),
            )
        return self.signup("Demo Reviewer", demo_email, secrets.token_urlsafe(16))

    def create_session_token(self, user: UserProfile) -> str:
        payload = {
            "uid": user.user_id,
            "exp": int(time.time()) + SESSION_TTL_SECONDS,
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        sig = hmac.new(self._secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def verify_session_token(self, token: str) -> Optional[UserProfile]:
        if not token or "." not in token:
            return None
        try:
            b64, sig = token.split(".", 1)
            expected_sig = hmac.new(self._secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected_sig):
                return None
            padded = b64 + "=" * (-len(b64) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                return None
            return self.get_user(str(payload.get("uid", "")))
        except Exception:
            return None
