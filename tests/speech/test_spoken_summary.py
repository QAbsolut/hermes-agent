"""Unit tests for the spoken-summary text layer (no model, no network)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from speech.synthesis import spoken_summary as ss

LONG = ("The rebuild finished after four minutes and changed nothing. The real cause was a gate "
        "defaulting to false for packaged plugins. Six columns were cut to four. "
        "Do not restart the gateway while the migration runs. " + "Context padding. " * 40)

assert len(LONG) > ss.GATE_CHARS


def test_short_reply_is_spoken_verbatim(monkeypatch):
    called = []
    monkeypatch.setattr(ss, "_ask_model", lambda *a, **k: called.append(1) or "x")
    short = "Docker is green, all nine stacks."
    assert ss.summarize_for_speech(short) == short
    assert not called, "a short reply must not cost a model call"


def test_extractive_is_bounded_and_invents_nothing():
    out = ss.extractive_summary(LONG)
    assert out and len(out.split()) <= ss.MAX_WORDS
    assert ss._numbers(out) <= ss._numbers(LONG)


def test_summary_is_used_when_clean(monkeypatch):
    monkeypatch.setattr(ss, "_ask_model", lambda *a, **k: "The rebuild finished and changed nothing.")
    assert ss.summarize_for_speech(LONG) == "The rebuild finished and changed nothing."


def test_invented_number_falls_back(monkeypatch):
    monkeypatch.setattr(ss, "_ask_model", lambda *a, **k: "The rebuild took 12 minutes.")
    out = ss.summarize_for_speech(LONG)
    assert "12" not in out
    assert ss._numbers(out) <= ss._numbers(LONG)


def test_runaway_summary_falls_back(monkeypatch):
    monkeypatch.setattr(ss, "_ask_model", lambda *a, **k: "word " * (ss.MAX_WORDS * 3))
    out = ss.summarize_for_speech(LONG)
    assert len(out.split()) <= ss.MAX_WORDS


def test_model_failure_falls_back(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no model")
    monkeypatch.setattr(ss, "_ask_model", boom)
    out = ss.summarize_for_speech(LONG)
    assert out == ss.extractive_summary(LONG)


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("HERMES_TTS_SPOKEN_SUMMARY", "0")
    assert ss.summarize_for_speech(LONG) == LONG
