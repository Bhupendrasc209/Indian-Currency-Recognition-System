import hashlib
import hmac
import secrets
import tomllib

from config import SECRETS_PATH


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000)
    return f"{salt}${digest.hex()}"


def load_users():
    if not SECRETS_PATH.exists():
        return {}
    return tomllib.loads(SECRETS_PATH.read_text(encoding="utf-8")).get("users", {})


def verify(username, password):
    stored = load_users().get(username)
    if not stored:
        return False
    salt = stored.split("$")[0]
    return hmac.compare_digest(hash_password(password, salt), stored)
