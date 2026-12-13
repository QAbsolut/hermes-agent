"""Unit tests for presence gating of speech (no network: the state read is patched)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from speech.voice import gating


def test_in_call_blocks_speech(monkeypatch):
    monkeypatch.setattr(gating, "presence_state", lambda *a, **k: {"in_call": True, "session_locked": False})
    assert gating.speech_blocked_reason() == "in_call"
    assert not gating.should_speak()


def test_locked_session_blocks_speech(monkeypatch):
    monkeypatch.setattr(gating, "presence_state", lambda *a, **k: {"in_call": False, "session_locked": True})
    assert gating.speech_blocked_reason() == "locked"


def test_unreachable_service_fails_open(monkeypatch):
    """Silence-by-accident is the worse failure: no sensor must never mean no speech."""
    monkeypatch.setattr(gating, "presence_state", lambda *a, **k: None)
    assert gating.speech_blocked_reason() is None
    assert gating.should_speak()


def test_unknown_presence_does_not_block(monkeypatch):
    monkeypatch.setattr(gating, "presence_state", lambda *a, **k: {
        "presence": "unknown", "reason": "camera_absent", "engaged": True,
        "in_call": False, "session_locked": False,
    })
    assert gating.should_speak()


def test_covered_lens_is_not_treated_as_away(monkeypatch):
    monkeypatch.setattr(gating, "presence_state", lambda *a, **k: {
        "presence": "unknown", "reason": "shutter_closed", "engaged": True,
        "in_call": False, "session_locked": False,
    })
    assert gating.should_speak()


def test_explicit_read_aloud_ignores_the_gate(monkeypatch):
    monkeypatch.setattr(gating, "presence_state", lambda *a, **k: {"in_call": True, "session_locked": False})
    assert gating.should_speak(mode="read")
    assert gating.should_speak(mode="read-aloud")
    assert not gating.should_speak(mode="conversation")


def test_respect_false_disables_the_gate(monkeypatch):
    monkeypatch.setattr(gating, "presence_state", lambda *a, **k: {"in_call": True, "session_locked": False})
    assert gating.should_speak(respect=False)
