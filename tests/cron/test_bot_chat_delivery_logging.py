"""A Bot Chat delivery that did not settle logs a sanitized WARNING naming the refusal.

``last_delivery_error`` alone left authority refusals (e.g. ``admission_conflict``) out of every
profile log; the failure was only visible in jobs.json. The release path must log the reason and
still scrub secrets out of it, without ever logging the payload.
"""
import logging

from bots import live_delivery as mailbox
from cron import scheduler_delivery as delivery

FAKE_SECRET = "sk-" + "A" * 32


def _prepare(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "state.db").write_text("")
    job = dict(id="tea", name="Tea", execution_id="run-1", deliver="bot-chat")
    return job


def _warnings(caplog):
    return "\n".join(r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)


def test_refused_delivery_logs_a_sanitized_warning(tmp_path, monkeypatch, caplog):
    job = _prepare(tmp_path, monkeypatch)

    def refuse(home, owner, message, *, delivery_id, notification_category="result", presentation=None):
        raise RuntimeError(f"admission_conflict: pin mismatch ({FAKE_SECRET})")

    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: {"session_id": "bot"})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", refuse)
    with caplog.at_level(logging.WARNING, logger="cron.scheduler_delivery"):
        error = delivery._deliver_to_bot_chat(job, "the report", "")
    assert error and "unverified" in error
    logged = _warnings(caplog)
    assert "RuntimeError" in logged and "admission_conflict" in logged
    assert FAKE_SECRET not in logged and FAKE_SECRET not in error
    assert "the report" not in logged  # the refusal log never carries the payload


def test_missing_canonical_bot_chat_is_logged(tmp_path, monkeypatch, caplog):
    job = _prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: None)
    with caplog.at_level(logging.WARNING, logger="cron.scheduler_delivery"):
        error = delivery._deliver_to_bot_chat(job, "the report", "")
    assert error and "no canonical Bot Chat" in error
    assert "no canonical Bot Chat" in _warnings(caplog)


def test_an_unsettled_receipt_logs_its_reason(tmp_path, monkeypatch, caplog):
    job = _prepare(tmp_path, monkeypatch)
    message = delivery.bot_chat_message(job, "the report")

    def failed(home, owner, message_arg, *, delivery_id, notification_category="result", presentation=None):
        assert message_arg == message
        return {"status": "failed", "message": message, "delivery_id": delivery_id,
                "reason": "provider_auth_or_access", "error": f"401 for key {FAKE_SECRET}"}

    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: {"session_id": "bot"})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", failed)
    with caplog.at_level(logging.WARNING, logger="cron.scheduler_delivery"):
        error = delivery._deliver_to_bot_chat(job, "the report", "")
    assert error and "failed" in error
    logged = _warnings(caplog)
    assert "401 for key" in logged and FAKE_SECRET not in logged and FAKE_SECRET not in error
