"""In-memory chat helpers and private conversation exports."""

import json
import uuid
from datetime import datetime


DEFAULT_TITLE = "New chat"
TITLE_MAX_LEN = 40


def _now():
    return datetime.now().isoformat(timespec="seconds")


def create_session(data):
    """Add an empty session, make it active and return its id."""
    session_id = uuid.uuid4().hex
    now = _now()
    data["sessions"][session_id] = {
        "title": DEFAULT_TITLE,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    data["active_id"] = session_id
    return session_id


def get_active_session(data):
    """Return the active session, creating one if there is none."""
    if data.get("active_id") not in data["sessions"]:
        create_session(data)
    return data["sessions"][data["active_id"]]


def set_active_session(data, session_id):
    if session_id not in data["sessions"]:
        raise KeyError(session_id)
    data["active_id"] = session_id


def rename_session(data, session_id, title):
    title = title.strip()
    if title:
        data["sessions"][session_id]["title"] = title
        data["sessions"][session_id]["updated_at"] = _now()


def delete_session(data, session_id):
    """Delete a session. If it was active, switch to the most recently
    updated remaining session, or create a fresh one if none are left."""
    data["sessions"].pop(session_id, None)
    if data.get("active_id") == session_id or data.get("active_id") not in data["sessions"]:
        remaining = list(reversed(list(data["sessions"])))
        if remaining:
            data["active_id"] = max(remaining, key=lambda sid: data["sessions"][sid]["updated_at"])
        else:
            create_session(data)


def append_message(data, session_id, message):
    """Append a message. The first user message becomes the title, unless
    the session was renamed."""
    session = data["sessions"][session_id]
    is_first_user_message = not any(m.get("role") == "user" for m in session["messages"])
    session["messages"].append(dict(message))
    if message.get("role") == "user" and is_first_user_message and session["title"] == DEFAULT_TITLE:
        text = " ".join(str(message.get("content", "")).split())
        if text:
            session["title"] = text if len(text) <= TITLE_MAX_LEN else text[:TITLE_MAX_LEN].rstrip() + "…"
    session["updated_at"] = _now()


def export_markdown(session):
    lines = [
        f"# {session.get('title', DEFAULT_TITLE)}",
        "",
        f"Date: {session.get('created_at', '')[:10]}",
        "",
    ]
    for msg in session.get("messages", []):
        speaker = "You" if msg.get("role") == "user" else "Assistant"
        lines.append(f"**{speaker}:** {msg.get('content', '')}")
        if msg.get("red_flags"):
            lines.append("")
            lines.append(f"> 🚨 Emergency symptoms detected: {', '.join(msg['red_flags'])}")
        lines.append("")
    lines.append("---")
    lines.append("*This summary is for educational purposes only and does not replace professional medical advice.*")
    return "\n".join(lines) + "\n"


def export_json(session):
    return json.dumps(session, ensure_ascii=False, indent=2)
