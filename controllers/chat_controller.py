import streamlit as st
from utils.symptoms import red_flag, extract_symptoms
from controllers.app_controller import enforce_rate_limit, save_data
from utils.storage import (
    create_session,
    get_active_session,
    set_active_session,
    rename_session,
    delete_session,
    append_message,
)
from prompts.system_prompt import build_system_prompt
from llm.router import get_llm_response
from llm.gemini_llm import AUTH_ERROR_RESPONSE, ERROR_RESPONSE


def _get_llm_messages(messages: list) -> list:
    """Convert session-state messages to LLM-ready format, excluding UI metadata.

    Returns a new list of dicts containing only 'role' and 'content'.
    Does not modify the original messages.
    """
    return [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if "role" in m and "content" in m
    ]


def list_chats() -> list:
    """Return ``(session_id, session)`` pairs, most recently updated first."""
    sessions = st.session_state.chat_sessions["sessions"]
    return sorted(sessions.items(), key=lambda item: item[1]["updated_at"], reverse=True)


def get_active_chat() -> tuple:
    """Return ``(session_id, session)`` for the active chat."""
    data = st.session_state.chat_sessions
    session = get_active_session(data)
    return data["active_id"], session


def _clear_chat_image():
    """Detach the uploaded image. A new version gives the uploader a new, empty widget."""
    st.session_state.pop("chat_image", None)
    st.session_state.image_uploader_version = st.session_state.get("image_uploader_version", 0) + 1


def new_chat():
    """Reuse the current chat if it is still empty."""
    if get_active_chat()[1]["messages"]:
        create_session(st.session_state.chat_sessions)
        save_data()
    st.session_state.symptom_intake = {}
    _clear_chat_image()


def switch_chat(session_id):
    if session_id != get_active_chat()[0]:
        set_active_session(st.session_state.chat_sessions, session_id)
        st.session_state.symptom_intake = {}
        _clear_chat_image()
        save_data()


def rename_chat(session_id, title):
    rename_session(st.session_state.chat_sessions, session_id, title)
    save_data(changed_id=session_id)


def delete_chat(session_id):
    data = st.session_state.chat_sessions
    if session_id not in data["sessions"]:
        raise KeyError(session_id)
    if session_id == data["active_id"]:
        st.session_state.symptom_intake = {}
        _clear_chat_image()
    delete_session(data, session_id)
    save_data(deleted_id=session_id)


def handle_retry(image_data=None, stream=False):
    """Keep the old answer until its replacement succeeds.

    Raises RateLimitExceeded before anything is dispatched.
    """
    enforce_rate_limit()
    messages = st.session_state.messages
    if messages and messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    return get_llm_response(
        build_system_prompt(symptom_intake=st.session_state.get("symptom_intake")),
        _get_llm_messages(messages),
        image_data,
        stream=stream,
    )


def handle_user_message(prompt, image_data=None, symptom_intake=None, stream=False):
    """Process user message, fetch LLM response, extract symptoms, update trend and save data.

    When ``stream`` is True, returns the generator produced by the LLM router
    instead of appending an assistant message. The view is responsible for
    consuming the stream, saving the accumulated response, and running symptom
    extraction once the stream completes. Symptom extraction, trend tracking and
    saving happen only for the completed (non-stream) path so partial streamed
    content is never counted as finished.

    Raises RateLimitExceeded before the message is saved or dispatched.
    """
    enforce_rate_limit()
    # Main previously exposed ``stream`` as the third positional argument,
    # while the symptom-intake feature used that position for its dictionary.
    # Accept the former form as well as the merged keyword-based calls.
    if isinstance(symptom_intake, bool) and stream is False:
        stream = symptom_intake
        symptom_intake = None

    if symptom_intake is None:
        symptom_intake = st.session_state.get("symptom_intake")

    data = st.session_state.chat_sessions
    append_message(data, data["active_id"], {
        "role": "user", "content": prompt, "red_flags": red_flag(prompt),
    })
    save_data()
    messages = st.session_state.messages
    answer = get_llm_response(
        build_system_prompt(symptom_intake=symptom_intake),
        _get_llm_messages(messages),
        image_data,
        stream=stream,
    )
    if stream or answer in (ERROR_RESPONSE, AUTH_ERROR_RESPONSE):
        return answer
    return handle_stream_complete(prompt, answer, origin=messages)


def handle_stream_complete(prompt, answer, is_retry=False, *, origin=None):
    """A completed turn already has a dashboard entry, even after logging back in."""
    state = st.session_state
    if origin is not None and origin is not state.get("messages"):
        return  # The user switched chats or logged out while the answer was streaming.
    severity = None
    if is_retry and state.messages and state.messages[-1]["role"] == "assistant":
        state.messages.pop()
    else:
        severity = len(extract_symptoms(prompt))
        state.severity_trend.append(severity)
    data = state.chat_sessions
    append_message(data, data["active_id"], {"role": "assistant", "content": answer})
    save_data(severity)
    return answer
