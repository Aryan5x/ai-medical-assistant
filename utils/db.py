"""SQLite persistence for accounts and their private app data."""

import hashlib
import hmac
import json
import secrets
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


DB_PATH = Path("data/medical_assistant.sqlite3")


class StaleData(Exception):
    """Another tab changed or cleared the account's saved data."""


@contextmanager
def _connect():
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.execute("PRAGMA journal_mode = WAL").fetchone()
        conn.executescript("""
            BEGIN;
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE,
                salt BLOB NOT NULL, password_hash BLOB NOT NULL,
                version INTEGER NOT NULL DEFAULT 0, active_id TEXT,
                FOREIGN KEY (id, active_id) REFERENCES chat_sessions (user_id, id)
                    DEFERRABLE INITIALLY DEFERRED
            );
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY NOT NULL, user_id INTEGER NOT NULL REFERENCES users,
                title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                UNIQUE (user_id, id)
            );
            CREATE TABLE IF NOT EXISTS messages (
                user_id INTEGER NOT NULL, session_id TEXT NOT NULL, position INTEGER NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL, red_flags TEXT,
                PRIMARY KEY (user_id, session_id, position),
                FOREIGN KEY (user_id, session_id) REFERENCES chat_sessions (user_id, id)
                    ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS health_records (
                id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users,
                severity INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS health_records_user ON health_records (user_id, id);
            COMMIT;
        """)


def create_user(username, salt, password_hash):
    with _connect() as conn:
        return conn.execute(
            "INSERT INTO users (username, salt, password_hash) VALUES (?, ?, ?)",
            (username, salt, password_hash),
        ).lastrowid


def get_user(username):
    with _connect() as conn:
        return conn.execute(
            "SELECT id, salt, password_hash FROM users WHERE username = ?", (username,),
        ).fetchone()


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=64 * 1024**2)


def register(username, password):
    username = username.strip().casefold()
    if not username:
        raise ValueError("Enter a username or email.")
    if len(password) < 12 or not password.strip():
        raise ValueError("Use a password with at least 12 characters.")
    salt = secrets.token_bytes(16)
    try:
        return create_user(username, salt, _hash(password, salt))
    except sqlite3.IntegrityError:
        raise ValueError("That username or email is already taken.") from None


def login(username, password):
    user = get_user(username.strip().casefold())
    # Do the same expensive work even when the username is unknown.
    digest = _hash(password, user["salt"] if user else bytes(16))
    if user and hmac.compare_digest(digest, user["password_hash"]):
        return user["id"]
    raise ValueError("Incorrect username or password.")


def check_version(user_id, version):
    with _connect() as conn:
        if not conn.execute("SELECT 1 FROM users WHERE id = ? AND version = ?", (user_id, version)).fetchone():
            raise StaleData


def load(user_id):
    """Read the account's chats, severity trend and version in one snapshot."""
    with _connect() as conn:
        conn.execute("BEGIN")
        user = conn.execute("SELECT active_id, version FROM users WHERE id = ?", (user_id,)).fetchone()
        if user is None:
            raise ValueError("Unknown account")

        sessions = {}
        for row in conn.execute(
            "SELECT id, title, created_at, updated_at FROM chat_sessions WHERE user_id = ? ORDER BY rowid",
            (user_id,),
        ):
            chat = dict(row)
            sid = chat.pop("id")
            sessions[sid] = {**chat, "messages": []}
        for sid, role, text, flags in conn.execute(
            "SELECT session_id, role, content, red_flags FROM messages "
            "WHERE user_id = ? ORDER BY session_id, position", (user_id,),
        ):
            message = {"role": role, "content": text}
            if flags is not None:
                message["red_flags"] = json.loads(flags)
            sessions[sid]["messages"].append(message)
        trend = [row[0] for row in conn.execute(
            "SELECT severity FROM health_records WHERE user_id = ? ORDER BY id", (user_id,),
        )]
        return {"active_id": user["active_id"], "sessions": sessions}, trend, user["version"]


def _save_session(conn, user_id, sid, chat):
    conn.execute(
        """INSERT INTO chat_sessions (user_id, id, title, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?) ON CONFLICT (user_id, id) DO UPDATE SET
           title = excluded.title, created_at = excluded.created_at, updated_at = excluded.updated_at""",
        (user_id, sid, chat["title"], chat["created_at"], chat["updated_at"]),
    )
    messages = chat["messages"]
    conn.execute("DELETE FROM messages WHERE user_id = ? AND session_id = ? AND position >= ?",
                 (user_id, sid, len(messages)))
    conn.executemany(
        """INSERT INTO messages (user_id, session_id, position, role, content, red_flags)
           VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (user_id, session_id, position) DO UPDATE SET
           role = excluded.role, content = excluded.content, red_flags = excluded.red_flags
           WHERE role != excluded.role OR content != excluded.content OR red_flags IS NOT excluded.red_flags""",
        ((user_id, sid, i, msg["role"], msg["content"],
          json.dumps(msg["red_flags"]) if "red_flags" in msg else None)
         for i, msg in enumerate(messages)),
    )


def _advance(conn, user_id, version, active_id):
    """Reject writes from a tab that still has an older copy of the account."""
    result = conn.execute(
        "UPDATE users SET version = version + 1, active_id = ? "
        "WHERE id = ? AND version = ?", (active_id, user_id, version),
    )
    if not result.rowcount:
        raise StaleData


def save(user_id, version, *, active_id, sessions, severity=None, deleted_id=None):
    """Save only the changed chats and the new health record together."""
    with _connect() as conn:
        _advance(conn, user_id, version, active_id)
        if deleted_id is not None:
            conn.execute("DELETE FROM chat_sessions WHERE user_id = ? AND id = ?", (user_id, deleted_id))
        for sid, chat in sessions.items():
            _save_session(conn, user_id, sid, chat)
        if severity is not None:
            conn.execute(
                "INSERT INTO health_records (user_id, severity) VALUES (?, ?)", (user_id, severity),
            )
        return version + 1


def clear(user_id, version):
    """Keep the account. Deleting chats also deletes their messages."""
    with _connect() as conn:
        _advance(conn, user_id, version, None)
        conn.execute("DELETE FROM health_records WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM chat_sessions WHERE user_id = ?", (user_id,))
        return version + 1
