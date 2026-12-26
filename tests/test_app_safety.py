import base64
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from utils import db


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test")
    monkeypatch.setattr("controllers.chat_controller.get_llm_response", lambda *args, **kwargs: "Test reply")
    return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10).run()


def click(app, label):
    next(b for b in app.button if label in b.label).click().run()
    assert not app.exception


def sign_in(app, name, mode="Log In"):
    app.radio[0].set_value(mode).run()
    app.text_input[0].set_value(name)
    app.text_input[1].set_value("synthetic passphrase")
    click(app, mode)
    assert app.chat_input


def test_emergency_alert_persists_after_rerun(app):
    click(app, "Continue as Guest")
    app.chat_input[0].set_value("I have chest pain").run()

    assert any("EMERGENCY" in element.value for element in app.error)

    app.run()

    assert any("EMERGENCY" in element.value for element in app.error)


def test_symptom_severity_slider_defaults_to_one_and_supports_one_to_ten(app):
    click(app, "Continue as Guest")
    severity_slider = next(
        slider for slider in app.slider if slider.label == "Symptom severity"
    )
    assert severity_slider.value == 1
    assert severity_slider.min == 1
    assert severity_slider.max == 10
    assert severity_slider.step == 1


def test_logout_switch_export_and_clear(app):
    assert not app.chat_input and not app.sidebar.button
    sign_in(app, "Alice", "Sign Up")
    app.chat_input[0].set_value("Alice has a headache and fever").run()
    alice = app.session_state["user_id"]
    original = db.load(alice)
    page_key = app.sidebar.radio[0].key
    app.sidebar.radio[0].set_value("Health Dashboard").run()
    app.session_state["report_text"] = "Alice's PDF"
    app.session_state["symptom_intake"] = {"primary_symptom": "headache"}
    click(app, "Log Out")
    assert not app.chat_input and not app.get("iframe")
    for key in ("user_id", "messages", "chat_sessions", "severity_trend", "report_text", "symptom_intake"):
        assert key not in app.session_state

    sign_in(app, "Bob", "Sign Up")
    assert app.sidebar.radio[0].key != page_key
    assert app.sidebar.radio[0].value == "Medical Assistant"
    assert app.session_state["severity_trend"] == [] and not app.get("iframe")
    app.chat_input[0].set_value("Bob has a cough").run()
    bob = app.session_state["user_id"]
    assert original[0]["active_id"] not in app.session_state["chat_sessions"]["sessions"]
    links = re.findall(r'base64,([^"]+)', app.get("iframe")[0].proto.srcdoc)
    assert len(links) == 2
    for encoded in links:
        summary = base64.b64decode(encoded).decode()
        assert "Bob" in summary and "Alice" not in summary
    click(app, "Clear All Data")
    click(app, "Yes, Delete Everything")
    assert db.load(bob)[:2] == ({"active_id": None, "sessions": {}}, [])
    assert db.login("bob", "synthetic passphrase") == bob
    assert db.load(alice) == original

    click(app, "Log Out")
    sign_in(app, "Alice")
    assert "Alice has a headache and fever" in [item.value for item in app.markdown]
    assert app.session_state["severity_trend"] == [2]
    click(app, "↺")
    assert db.load(alice)[1] == [2]


def test_guest_never_creates_storage(app):
    click(app, "Continue as Guest")
    app.chat_input[0].set_value("Guest has a fever").run()
    assert app.session_state["severity_trend"] == [1]
    assert app.get("iframe")
    click(app, "Clear All Data")
    click(app, "Yes, Delete Everything")
    assert not app.session_state["messages"]
    click(app, "Log Out")
    assert not db.DB_PATH.exists()
    assert not list(Path.cwd().glob("*.json*"))


def test_stale_tab_does_not_restore_cleared_chats(app):
    sign_in(app, "Alice", "Sign Up")
    app.chat_input[0].set_value("Old question").run()
    db.clear(app.session_state["user_id"], app.session_state["version"])
    app.run()
    assert any("Another tab" in w.value for w in app.warning)
    assert not app.session_state["messages"] and not app.get("iframe")
