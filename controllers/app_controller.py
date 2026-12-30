import sqlite3
from uuid import uuid4

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from utils import db, storage
from utils.rate_limit import RateLimitExceeded, get_limiter


def start_session(user_id, username):
    st.session_state.clear()
    st.session_state.user_id = user_id  # None means the visitor explicitly chose guest mode.
    st.session_state.username = username


def enforce_rate_limit():
    """Count one LLM-backed user action, or raise RateLimitExceeded if none are left."""
    user_id = st.session_state.get("user_id")
    if user_id is not None:
        key = f"user:{user_id}"
    else:
        # Unlike anything in session_state, this id survives logout and Clear All Data.
        ctx = get_script_run_ctx(suppress_warning=True)
        key = f"session:{ctx.session_id if ctx else None}"
    allowed, retry_after = get_limiter().check(key)
    if not allowed:
        raise RateLimitExceeded(retry_after)


def _guard_storage(action):
    """Discard stale state before rendering or accepting another action."""
    def run(*args, **kwargs):
        try:
            return action(*args, **kwargs)
        except db.StaleData:
            start_session(st.session_state.user_id, st.session_state.username)
            st.session_state.notice = "Another tab changed your data. Please try again."
        except (sqlite3.Error, ValueError):
            st.session_state.clear()
            st.session_state.notice = "Storage unavailable. Please log in again."
        st.rerun()
    return run


@_guard_storage
def init_app_state():
    state = st.session_state
    if "chat_sessions" in state:
        if state.user_id is not None:
            db.check_version(state.user_id, state.version)
        return
    # Streamlit can restore unkeyed widgets from the previous browser session.
    state.widget_scope = uuid4().hex
    if state.user_id is None:
        state.chat_sessions = {"active_id": None, "sessions": {}}
        state.severity_trend = []
    else:
        state.chat_sessions, state.severity_trend, state.version = db.load(state.user_id)
    state.messages = storage.get_active_session(state.chat_sessions)["messages"]
    state.symptom_intake = {}


@_guard_storage
def save_data(severity=None, *, changed_id=None, deleted_id=None):
    state = st.session_state
    data = state.chat_sessions
    state.messages = storage.get_active_session(data)["messages"]
    if state.user_id is not None:
        sid = changed_id or data["active_id"]
        state.version = db.save(
            state.user_id, state.version, active_id=data["active_id"],
            sessions={sid: data["sessions"][sid]}, severity=severity, deleted_id=deleted_id,
        )


@_guard_storage
def clear_all_data():
    state = st.session_state
    if state.user_id is not None:
        db.clear(state.user_id, state.version)
    start_session(state.user_id, state.username)
