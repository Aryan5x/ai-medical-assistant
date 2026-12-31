"""Focused tests for chat-session transitions and symptom-intake prompts."""

import pytest


class _SessionState(dict):
    """Small stand-in supporting both attribute and key access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


@pytest.fixture
def controller(monkeypatch):
    from controllers import chat_controller

    monkeypatch.setattr(chat_controller, "get_llm_response", lambda *args, **kwargs: "Test response")
    return chat_controller


def _session(title, message):
    return {
        "title": title,
        "created_at": "2026-01-01T10:00:00",
        "updated_at": "2026-01-01T10:00:00",
        "messages": [{"role": "user", "content": message, "red_flags": []}],
    }


def _state(active_id="one"):
    return _SessionState(
        user_id=None,
        chat_sessions={
            "active_id": active_id,
            "sessions": {
                "one": _session("One", "Message one"),
                "two": _session("Two", "Message two"),
            },
        },
        messages=[],
        severity_trend=[],
        symptom_intake={"primary_symptom": "headache", "severity": 4},
    )


def test_switch_chat_clears_symptom_intake(controller, monkeypatch):
    state = _state()
    monkeypatch.setattr(controller.st, "session_state", state)

    previous = state.messages
    controller.switch_chat("two")
    controller.handle_stream_complete("Old", "Late reply", origin=previous)
    assert len(state.messages) == 1
    assert state.symptom_intake == {}
    assert state.chat_sessions["active_id"] == "two"
    assert state.messages[0]["content"] == "Message two"


def test_foreign_chat_id_is_rejected(controller, monkeypatch):
    state = _state()
    monkeypatch.setattr(controller.st, "session_state", state)
    for action in (controller.switch_chat, controller.delete_chat):
        with pytest.raises(KeyError):
            action("foreign")
    with pytest.raises(KeyError):
        controller.rename_chat("foreign", "changed")
    assert state.chat_sessions == _state().chat_sessions


def test_delete_active_chat_clears_symptom_intake(controller, monkeypatch):
    state = _state()
    monkeypatch.setattr(controller.st, "session_state", state)

    controller.delete_chat("one")

    assert state.symptom_intake == {}
    assert state.chat_sessions["active_id"] == "two"
    assert state.messages[0]["content"] == "Message two"


def test_delete_non_active_chat_preserves_symptom_intake(controller, monkeypatch):
    state = _state()
    monkeypatch.setattr(controller.st, "session_state", state)

    controller.delete_chat("two")

    assert state.symptom_intake == {"primary_symptom": "headache", "severity": 4}
    assert state.chat_sessions["active_id"] == "one"


@pytest.mark.parametrize("action, args, kept", [
    ("new_chat", (), False),
    ("switch_chat", ("two",), False),
    ("delete_chat", ("one",), False),
    ("switch_chat", ("one",), True),
    ("delete_chat", ("two",), True),
])
def test_chat_image_is_kept_only_while_the_chat_stays_active(controller, monkeypatch, action, args, kept):
    state = _state()
    state.update(chat_image=("file", "image"), image_uploader_version=3)
    monkeypatch.setattr(controller.st, "session_state", state)

    getattr(controller, action)(*args)

    assert ("chat_image" in state) == kept
    assert state.image_uploader_version == (3 if kept else 4)


def test_normal_message_and_retry_keep_same_chat_symptom_context(controller, monkeypatch):
    state = _state()
    monkeypatch.setattr(controller.st, "session_state", state)
    prompts = []

    def fake_llm(prompt, messages, image=None, stream=False):
        prompts.append(prompt)
        return "Test response"

    monkeypatch.setattr(controller, "get_llm_response", fake_llm)

    controller.handle_user_message("New message")
    before = list(state.messages)
    controller.handle_retry()
    assert state.messages == before  # Keep the old answer while waiting for a new one.
    controller.handle_stream_complete("New message", "Replacement", is_retry=True)
    assert state.messages[-1]["content"] == "Replacement"
    assert len(state.severity_trend) == 1

    assert len(prompts) == 2
    assert all("Primary symptom: headache" in prompt for prompt in prompts)
    assert all("Severity (1-10): 4" in prompt for prompt in prompts)
    assert state.symptom_intake == {"primary_symptom": "headache", "severity": 4}
