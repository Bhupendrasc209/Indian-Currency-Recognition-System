import getpass
import re

from auth.authentication import hash_password, load_users
from config import SECRETS_PATH

name = input("New username: ").strip()
if not re.fullmatch(r"[A-Za-z0-9_-]{3,30}", name):
    raise SystemExit("Use 3-30 letters, numbers, _ or -")
password = getpass.getpass("Password (min 8, hidden while typing): ")
if len(password) < 8 or password != getpass.getpass("Repeat password: "):
    raise SystemExit("Password too short or does not match.")

users = load_users()
users[name] = hash_password(password)
SECRETS_PATH.parent.mkdir(exist_ok=True)
text = "[users]\n" + "".join(f'{u} = "{h}"\n' for u, h in users.items())
SECRETS_PATH.write_text(text, encoding="utf-8")
print("Account saved.")
