"""Rate limiter unit tests, plus enforcement through the controllers and the real UI."""

import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from controllers import app_controller, chat_controller, pdf_controller
from llm.gemini_llm import ERROR_RESPONSE
from utils import db, rate_limit
from utils.pdf_validation import PdfExtractionResult
from utils.rate_limit import RateLimiter, RateLimitExceeded, get_limiter

ROOT = Path(__file__).resolve().parents[1]


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


# ---------- Limiter ----------

def test_cap_enforced_and_keys_are_separate(clock):
    limiter = RateLimiter(2, 60, clock)
    assert [limiter.check("a")[0] for _ in range(3)] == [True, True, False]
    assert limiter.check("b") == (True, 0.0)


def test_window_rolls_and_reports_wait_time(clock):
    limiter = RateLimiter(2, 60, clock)
    limiter.check("a")
    clock.now += 40
    limiter.check("a")
    assert limiter.check("a") == (False, 20)
    clock.now += 19
    assert limiter.check("a") == (False, 1)
    clock.now += 1  # Only the first request has expired.
    assert limiter.check("a")[0]
    assert limiter.check("a") == (False, 40)


def test_blocked_attempts_do_not_extend_the_wait(clock):
    limiter = RateLimiter(1, 60, clock)
    limiter.check("a")
    for _ in range(5):
        clock.now += 10
        assert not limiter.check("a")[0]
    clock.now += 10
    assert limiter.check("a")[0]


def test_expired_keys_are_dropped(clock):
    limiter = RateLimiter(2, 60, clock)
    for i in range(100):
        limiter.check(f"old-{i}")
    clock.now += 30
    limiter.check("recent")
    clock.now += 30
    limiter.check("new")
    assert set(limiter._requests) == {"recent", "new"}


def test_concurrent_requests_never_exceed_cap(clock):
    limiter = RateLimiter(50, 60, clock)
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda _: limiter.check("a")[0], range(500)))
    assert sum(results) == 50


def test_module_does_not_import_streamlit():
    code = "import sys, utils.rate_limit; sys.exit('streamlit' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


@pytest.mark.parametrize("wait, text", [
    (0.2, "about 1 second."), (19.1, "about 20 seconds."), (119, "about 119 seconds."), (130, "about 3 minutes."),
])
def test_message_has_approximate_wait(wait, text):
    exc = RateLimitExceeded(wait)
    assert exc.retry_after == wait
    assert str(exc).endswith(text)


# ---------- Settings ----------

def test_settings_default_without_warning(monkeypatch, caplog):
    monkeypatch.delenv("RATE_LIMIT_MAX_REQUESTS", raising=False)
    monkeypatch.delenv("RATE_LIMIT_WINDOW_SECONDS", raising=False)
    limiter = get_limiter()
    assert (limiter.max_requests, limiter.window_seconds) == (10, 60)
    assert not caplog.records


def test_settings_read_from_env(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_MAX_REQUESTS", "3")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "120")
    limiter = get_limiter()
    assert (limiter.max_requests, limiter.window_seconds) == (3, 120)
    assert get_limiter() is limiter


@pytest.mark.parametrize("bad", ["abc", "", "0", "-5", "1.5", "nan"])
def test_invalid_settings_fall_back_with_warning(monkeypatch, caplog, bad):
    monkeypatch.setenv("RATE_LIMIT_MAX_REQUESTS", bad)
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", bad)
    with caplog.at_level(logging.WARNING):
        limiter = get_limiter()
    assert (limiter.max_requests, limiter.window_seconds) == (10, 60)
    assert "RATE_LIMIT_MAX_REQUESTS" in caplog.text
    assert "RATE_LIMIT_WINDOW_SECONDS" in caplog.text


# ---------- Keys ----------

@pytest.fixture
def visitor(monkeypatch):
    """Switch the identity that enforce_rate_limit sees."""
    def become(user_id, session_id):
        monkeypatch.setattr(app_controller.st, "session_state", {"user_id": user_id})
        monkeypatch.setattr(
            app_controller, "get_script_run_ctx", lambda **kwargs: SimpleNamespace(session_id=session_id),
        )
    return become


def test_logged_in_user_stays_limited_across_sessions(visitor, monkeypatch, clock):
    monkeypatch.setattr(rate_limit, "_limiter", RateLimiter(1, 60, clock))
    visitor(7, "tab-one")
    app_controller.enforce_rate_limit()
    visitor(7, "tab-two")
    with pytest.raises(RateLimitExceeded):
        app_controller.enforce_rate_limit()
    visitor(8, "tab-two")
    app_controller.enforce_rate_limit()


def test_guests_are_separate(visitor, monkeypatch, clock):
    monkeypatch.setattr(rate_limit, "_limiter", RateLimiter(1, 60, clock))
    visitor(None, "7")
    app_controller.enforce_rate_limit()
    with pytest.raises(RateLimitExceeded):
        app_controller.enforce_rate_limit()
    visitor(None, "8")
    app_controller.enforce_rate_limit()
    visitor(7, "7")  # A user id never collides with an equal session id.
    app_controller.enforce_rate_limit()


# ---------- Real app ----------

@pytest.fixture
def llm(monkeypatch):
    """Record LLM calls from both controllers. Set ``llm.reply`` to change the answer."""
    fake = SimpleNamespace(calls=[], reply="Test reply")

    def respond(*args, **kwargs):
        fake.calls.append(args)
        return fake.reply

    monkeypatch.setattr(chat_controller, "get_llm_response", respond)
    monkeypatch.setattr(pdf_controller, "get_llm_response", respond)
    return fake


@pytest.fixture
def new_app(tmp_path, monkeypatch, clock, llm):
    """Open the app as a guest or user, with a cap of 2 requests per 60 seconds."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test")
    monkeypatch.setattr(rate_limit, "_limiter", RateLimiter(2, 60, clock))
    report = PdfExtractionResult(text="WBC 7.2", page_count=1, was_truncated=False, original_char_count=7)
    monkeypatch.setattr("views.pdf_view.extract_pdf_text", lambda _: report)

    def open_app(user_id=None):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10)
        app.session_state["user_id"] = user_id
        app.session_state["username"] = None if user_id is None else "alice"
        return app.run()

    return open_app


def send(app, text):
    app.chat_input[0].set_value(text).run()
    assert not app.exception


def click(app, label):
    next(b for b in app.button if label in b.label).click().run()
    assert not app.exception


def open_report(app):
    app.sidebar.radio[0].set_value("Medical Report Explainer").run()
    app.file_uploader[0].set_value(("report.pdf", b"%PDF", "application/pdf")).run()
    assert not app.exception


def limit_warnings(app):
    return [w.value for w in app.warning if "Please try again in about" in w.value]


def test_blocked_chat_is_not_sent_or_saved_and_recovers(new_app, llm, clock):
    db.init_db()
    user_id = db.register("alice", "synthetic passphrase")
    app = new_app(user_id)
    send(app, "First")
    send(app, "Second")
    saved = db.load(user_id)
    assert not limit_warnings(app)

    clock.now += 15
    send(app, "I have a cough")

    assert "about 45 seconds" in limit_warnings(app)[0]
    assert [c.value for c in app.code] == ["I have a cough"]
    assert not any("EMERGENCY" in e.value for e in app.error)
    assert len(llm.calls) == 2
    assert db.load(user_id) == saved
    assert app.session_state["messages"][-1]["role"] == "assistant"

    clock.now += 45
    send(app, "I have a cough")
    assert not limit_warnings(app)
    assert len(llm.calls) == 3
    assert [m["content"] for m in app.session_state["messages"]][-2:] == ["I have a cough", "Test reply"]


def test_blocked_user_is_still_blocked_in_a_new_session(new_app, llm):
    db.init_db()
    user_id = db.register("alice", "synthetic passphrase")
    first = new_app(user_id)
    send(first, "First")
    send(first, "Second")

    second = new_app(user_id)
    send(second, "Third")
    assert limit_warnings(second)
    assert len(llm.calls) == 2


def test_red_flag_alert_still_shown_when_blocked(new_app, llm):
    app = new_app()
    send(app, "First")
    send(app, "Second")
    assert not any("EMERGENCY" in e.value for e in app.error)

    send(app, "I have chest pain")

    assert any("EMERGENCY" in e.value and "chest pain" in e.value for e in app.error)
    assert limit_warnings(app)
    assert len(llm.calls) == 2


def test_blocked_retry_keeps_reply_and_alert(new_app, llm):
    app = new_app()
    send(app, "I have chest pain")
    click(app, "↺")
    before = list(app.session_state["messages"])

    click(app, "↺")

    assert limit_warnings(app)
    assert any("EMERGENCY" in e.value for e in app.error)
    assert app.session_state["messages"] == before
    assert before[-1] == {"role": "assistant", "content": "Test reply"}
    assert len(llm.calls) == 2


def test_failed_llm_calls_count(new_app, llm):
    llm.reply = ERROR_RESPONSE
    app = new_app()
    send(app, "First")
    send(app, "Second")
    send(app, "Third")
    assert limit_warnings(app)
    assert len(llm.calls) == 2


def test_logout_does_not_reset_a_guest_limit(new_app, llm):
    app = new_app()
    send(app, "First")
    send(app, "Second")
    click(app, "Log Out")
    click(app, "Continue as Guest")
    send(app, "Third")
    assert limit_warnings(app)
    assert len(llm.calls) == 2


def test_pdf_explain_blocked_by_chat_requests(new_app, llm):
    app = new_app()
    send(app, "First")
    send(app, "Second")
    open_report(app)

    click(app, "Explain Report")

    assert limit_warnings(app)
    assert not app.session_state["report_messages"]
    assert len(llm.calls) == 2


def test_pdf_followup_blocked_then_chat_blocked(new_app, llm, monkeypatch):
    # The PDF page calls st.rerun() on every run once a report is explained, which
    # never settles under AppTest. Record reruns instead of performing them.
    reruns = []
    monkeypatch.setattr("streamlit.rerun", lambda *args, **kwargs: reruns.append(1))
    app = new_app()
    open_report(app)
    click(app, "Explain Report")
    app.run()  # Show the question box, as the skipped rerun would have.
    send(app, "Is my WBC normal?")
    before = list(app.session_state["report_messages"])
    assert len(before) == 3

    reruns.clear()
    send(app, "Anything else?")

    assert not reruns  # A rerun would erase the warning.
    assert limit_warnings(app)
    assert [c.value for c in app.code] == ["Anything else?"]
    assert app.session_state["report_messages"] == before

    app.sidebar.radio[0].set_value("Medical Assistant").run()
    send(app, "I have a cough")
    assert limit_warnings(app)
    assert not app.session_state["messages"]
    assert len(llm.calls) == 2


# ---------- Direct controller calls ----------

@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("call", [
    lambda stream: chat_controller.handle_user_message("Hi", stream=stream),
    lambda stream: chat_controller.handle_retry(stream=stream),
    lambda stream: pdf_controller.explain_report("WBC 7.2", stream=stream),
    lambda stream: pdf_controller.ask_pdf_followup("Normal?", stream=stream),
], ids=["chat", "retry", "explain", "followup"])
def test_direct_controller_calls_raise_when_called(call, stream, visitor, monkeypatch, clock, llm):
    """The check must run on the call itself, not when a returned stream is first read."""
    monkeypatch.setattr(rate_limit, "_limiter", RateLimiter(1, 60, clock))
    visitor(None, "script")
    app_controller.enforce_rate_limit()
    with pytest.raises(RateLimitExceeded) as caught:
        call(stream)
    assert caught.value.retry_after == 60
    assert not llm.calls
