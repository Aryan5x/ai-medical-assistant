"""Tests for chat helpers, SQLite persistence and chat UI."""

import json
import sqlite3

import pytest

from utils import db, storage


class TestSessionManagement:
    @pytest.fixture
    def data(self):
        return {"active_id": None, "sessions": {}}

    def test_create_session_becomes_active(self, data):

        session_id = storage.create_session(data)

        assert data["active_id"] == session_id
        session = data["sessions"][session_id]
        assert session["title"] == storage.DEFAULT_TITLE
        assert session["messages"] == []
        assert session["created_at"] and session["updated_at"]

    def test_get_active_session_creates_one_when_empty(self, data):

        session = storage.get_active_session(data)

        assert data["active_id"] in data["sessions"]
        assert data["sessions"][data["active_id"]] is session

    def test_switch_session(self, data):
        first = storage.create_session(data)
        storage.create_session(data)

        storage.set_active_session(data, first)

        assert data["active_id"] == first

    def test_switch_to_unknown_session_raises(self, data):
        storage.create_session(data)

        with pytest.raises(KeyError):
            storage.set_active_session(data, "nope")

    def test_rename_session(self, data):
        session_id = storage.create_session(data)

        storage.rename_session(data, session_id, "  Knee pain  ")

        assert data["sessions"][session_id]["title"] == "Knee pain"

    def test_rename_to_blank_keeps_old_title(self, data):
        session_id = storage.create_session(data)
        storage.rename_session(data, session_id, "Knee pain")

        storage.rename_session(data, session_id, "   ")

        assert data["sessions"][session_id]["title"] == "Knee pain"

    def test_delete_inactive_session_keeps_active(self, data):
        first = storage.create_session(data)
        second = storage.create_session(data)

        storage.delete_session(data, first)

        assert first not in data["sessions"]
        assert data["active_id"] == second

    def test_delete_active_session_switches_to_another(self, data):
        first = storage.create_session(data)
        second = storage.create_session(data)

        storage.delete_session(data, second)

        assert data["active_id"] == first

    def test_delete_last_session_creates_fresh_one(self, data):
        only = storage.create_session(data)

        storage.delete_session(data, only)

        assert only not in data["sessions"]
        assert len(data["sessions"]) == 1
        assert data["active_id"] in data["sessions"]

    def test_append_message_sets_title_from_first_user_message(self, data):
        session_id = storage.create_session(data)

        storage.append_message(data, session_id, {"role": "user", "content": "I have had a headache for three days now and it is getting worse"})
        storage.append_message(data, session_id, {"role": "assistant", "content": "Sorry to hear that."})
        storage.append_message(data, session_id, {"role": "user", "content": "Second question"})

        session = data["sessions"][session_id]
        assert len(session["messages"]) == 3
        assert session["title"].startswith("I have had a headache")
        assert len(session["title"]) <= storage.TITLE_MAX_LEN + 1  # + ellipsis

    def test_append_message_keeps_renamed_title(self, data):
        session_id = storage.create_session(data)
        storage.rename_session(data, session_id, "My chat")

        storage.append_message(data, session_id, {"role": "user", "content": "Hello"})

        assert data["sessions"][session_id]["title"] == "My chat"


class TestExports:
    def _session(self):
        return {
            "title": "Headache",
            "created_at": "2026-12-20T10:00:00",
            "updated_at": "2026-12-20T10:05:00",
            "messages": [
                {"role": "user", "content": "I have a headache", "red_flags": []},
                {"role": "assistant", "content": "Drink water and rest."},
            ],
        }

    def test_export_markdown(self):
        md = storage.export_markdown(self._session())

        assert md.startswith("# Headache")
        assert "2026-12-20" in md
        assert "**You:** I have a headache" in md
        assert "**Assistant:** Drink water and rest." in md
        assert "educational" in md.lower()

    def test_export_markdown_includes_emergency_flags(self):
        session = self._session()
        session["messages"][0]["red_flags"] = ["chest pain"]

        assert "chest pain" in storage.export_markdown(session)

    def test_export_json(self):
        session = self._session()

        exported = json.loads(storage.export_json(session))

        assert exported["title"] == "Headache"
        assert exported["created_at"] == "2026-12-20T10:00:00"
        assert exported["messages"] == session["messages"]


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db.init_db()


def test_accounts(database):
    password = "synthetic passphrase"
    alice = db.register(" Alice ", password)
    db.register("bob@example.org", password)
    assert db.login("ALICE", password) == alice
    a, b = db.get_user("alice"), db.get_user("bob@example.org")
    assert a["salt"] != b["salt"]
    assert a["password_hash"] != b["password_hash"]
    assert password.encode() not in db.DB_PATH.read_bytes()
    for username, invalid in [("", password), ("new", "short"), ("Alice", password)]:
        with pytest.raises(ValueError):
            db.register(username, invalid)
    for username in ["alice", "unknown"]:
        with pytest.raises(ValueError, match="Incorrect"):
            db.login(username, "wrong password")


def test_foreign_chats_rollback_and_stale_writes(database):
    alice, bob = [db.create_user(name, b"salt", b"hash") for name in ("a", "b")]
    data, _, version = db.load(alice)
    chat_id = storage.create_session(data)
    storage.append_message(data, chat_id, {"role": "user", "content": "Private"})
    version = db.save(alice, version, **data, severity=0)
    empty, _, other_version = db.load(bob)
    with pytest.raises(sqlite3.IntegrityError):
        db.save(bob, other_version, **data)
    with pytest.raises(sqlite3.IntegrityError):
        db.save(bob, other_version, active_id=chat_id, sessions={})
    assert db.load(bob) == (empty, [], other_version)
    assert db.load(alice) == (data, [0], version)
    with pytest.raises(db.StaleData):
        db.clear(alice, version - 1)
    db.clear(alice, version)
    with pytest.raises(db.StaleData):
        db.save(alice, version, **data)
    assert db.load(alice) == (empty, [], version + 1)


class TestChatUI:
    """End-to-end checks of the sidebar and chat wiring with Streamlit's AppTest."""

    @pytest.fixture
    def app_env(self, tmp_path, database, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setattr("controllers.chat_controller.get_llm_response", lambda *args, **kwargs: "Test response")
        self.user_id = db.register("tester", "test password")
        return tmp_path / "chat_sessions.json"

    def _new_app(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path))
        app.session_state["user_id"] = self.user_id
        app.session_state["username"] = "tester"
        return app.run()

    def test_chat_and_emergency_alert_survive_reload(self, app_env):
        app = self._new_app()
        app.chat_input[0].set_value("I have chest pain").run()

        reloaded = self._new_app()  # fresh session, like a browser reload

        texts = [m.value for m in reloaded.markdown]
        assert "I have chest pain" in texts
        assert "Test response" in texts
        assert any("EMERGENCY" in e.value for e in reloaded.error)
        assert reloaded.get("iframe")[0].proto.srcdoc.count("download=") == 2

    def test_new_chat_switch_rename_and_delete(self, app_env):
        app = self._new_app()
        app.chat_input[0].set_value("First question").run()
        app.sidebar.button[0].click().run()  # ➕ New Chat

        assert len(app.sidebar.selectbox[0].options) == 2
        assert "First question" not in [m.value for m in app.markdown]

        first_id = next(
            sid for sid, s in db.load(self.user_id)[0]["sessions"].items() if s["messages"]
        )
        app.sidebar.selectbox[0].set_value(first_id).run()
        assert "First question" in [m.value for m in app.markdown]

        data, _, _ = db.load(self.user_id)
        assert data["active_id"] == first_id

        app.text_input(key=f"rename_{first_id}").set_value("Renamed chat")
        app.button(key=f"rename_save_{first_id}").click().run()
        assert db.load(self.user_id)[0]["sessions"][first_id]["title"] == "Renamed chat"

        app.button(key="delete_chat").click().run()
        next(b for b in app.button if b.label == "Yes, Delete Chat").click().run()

        data, _, _ = db.load(self.user_id)
        assert first_id not in data["sessions"]
        assert len(data["sessions"]) == 1
        assert "First question" not in [m.value for m in app.markdown]

    def test_legacy_files_are_not_imported(self, app_env):
        old = '{"active_id": "old", "sessions": {"old": {"title": "Private", "messages": []}}}'
        app_env.write_text(old)
        trend = app_env.with_name("health_data.json")
        trend.write_text("[7]")
        app = self._new_app()
        assert not app.exception
        assert "old" not in app.session_state["chat_sessions"]["sessions"]
        assert app.session_state["severity_trend"] == []
        assert app_env.read_text() == old and trend.read_text() == "[7]"

    def test_clear_all_data_removes_saved_chats(self, app_env):
        app = self._new_app()
        app.chat_input[0].set_value("Private question").run()
        app_env.with_name("chat_sessions.json.bak").write_text("old", encoding="utf-8")

        next(b for b in app.sidebar.button if "Clear All Data" in b.label).click().run()
        next(b for b in app.button if b.label == "Yes, Delete Everything").click().run()

        assert app_env.with_name("chat_sessions.json.bak").read_text() == "old"
        assert "Private question" not in [m.value for m in app.markdown]
        reloaded = self._new_app()
        assert "Private question" not in [m.value for m in reloaded.markdown]
