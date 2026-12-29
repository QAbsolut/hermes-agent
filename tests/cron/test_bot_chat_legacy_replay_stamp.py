"""A legacy Bot Chat backlog replayed later is stamped with when it was recorded.

A parked record keeps the ``sequence`` it was created with; a days-old backlog handed to the
Bot Chat must not read as fresh output. The stamp is derived from the record alone so a same-id
resend carries the identical message (the authority refuses a changed payload).
"""
import calendar
import json
import time

from bots import live_delivery as mailbox
from cron.bot_chat_legacy import _replay_message, drain_legacy_pending


def _seed(home, sequence):
    pending = home / "cron" / "bot_chat_pending"
    pending.mkdir(parents=True, exist_ok=True)
    (home / "state.db").write_text("")
    key = "a" * 64
    record = dict(id=key, status="queued", job={"id": "j1", "name": "Digest"}, content="the report",
                  home=str(home), for_failure=False, sequence=sequence)
    (pending / f"{key}.json").write_text(json.dumps(record))
    return key, record


def test_an_old_backlog_record_is_stamped_with_its_original_date(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    recorded = calendar.timegm((2026, 12, 17, 2, 3, 0, 0, 0, 0))
    _, record = _seed(tmp_path, int(recorded * 1_000_000_000))
    admitted = []

    def fake_deliver(home, owner, message, *, delivery_id, notification_category="result", presentation=None):
        admitted.append(message)
        return {"status": "queued", "message": message, "delivery_id": delivery_id}

    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: {"session_id": "bot"})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", fake_deliver)
    drain_legacy_pending()
    [message] = admitted
    assert message.startswith("[Delayed delivery — recorded 2026-12-17 02:03 UTC;")
    assert 'Cronjob "Digest" output' in message and "the report" in message
    assert _replay_message(record) == message  # a same-id resend carries the identical message


def test_a_fresh_or_undated_record_is_not_stamped(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for sequence in (time.time_ns(), 1):
        _, record = _seed(tmp_path, sequence)
        message = _replay_message(record)
        assert "Delayed delivery" not in message and "the report" in message
