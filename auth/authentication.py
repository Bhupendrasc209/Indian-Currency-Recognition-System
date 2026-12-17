
import sqlite3
import hashlib
import hmac
import secrets
import tomllib

from pathlib import Path
from config import SECRETS_PATH

DB_PATH = Path(__file__).resolve().parent.parent / "users.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Migrate existing accounts from the old TOML file.
    if SECRETS_PATH.exists():
        old_users = tomllib.loads(
            SECRETS_PATH.read_text(encoding="utf-8")
        ).get("users", {})

        for username, password_hash in old_users.items():
            connection.execute(
                """
                INSERT OR IGNORE INTO users
                (username, password_hash)
                VALUES (?, ?)
                """,
                (username, password_hash)
            )

    connection.commit()
    return connection


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        bytes.fromhex(salt),
        600_000
    )

    return f"{salt}${digest.hex()}"


def register_user(username, password):
    username = username.strip()

    if not username or not password:
        raise ValueError("Username and password are required.")

    if len(username) < 3:
        raise ValueError("Username must contain at least 3 characters.")

    if len(password) < 6:
        raise ValueError("Password must contain at least 6 characters.")

    password_hash = hash_password(password)

    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO users (username, password_hash)
                VALUES (?, ?)
                """,
                (username, password_hash)
            )

        return True

    except sqlite3.IntegrityError:
        raise ValueError("This username is already registered.")


def verify(username, password):
    username = username.strip()

    if not username or not password:
        return False

    with get_connection() as connection:
        result = connection.execute(
            """
            SELECT password_hash
            FROM users
            WHERE username = ?
            """,
            (username,)
        ).fetchone()

    if not result:
        return False

    stored = result[0]
    salt = stored.split("$")[0]

    return hmac.compare_digest(
        hash_password(password, salt),
        stored
    )
