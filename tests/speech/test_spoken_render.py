"""Unit tests for the shared spoken-rendering policy (no model, no network, no audio)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from speech.synthesis import spoken_render as sr
from speech.synthesis import spoken_summary as ss

LONG = ("The rebuild finished after four minutes and changed nothing. The real cause was a gate "
        "defaulting to false for packaged plugins. Six columns were cut to four. "
        "Do not restart the gateway while the migration runs. " + "Context padding. " * 40)

SHORT = "All nine stacks are green."
assert len(LONG) > sr.TIERS["brief"].gate_chars


@pytest.fixture(autouse=True)
def _no_config_tier(monkeypatch):
    """The user's own config must not decide these assertions."""
    monkeypatch.setattr(sr, "_config_tier", lambda: None)


def test_short_reply_is_verbatim_in_every_tier():
    for tier in ("headline", "brief", "full"):
        assert sr.render_for_speech(SHORT, tier=tier) == SHORT


def test_full_tier_never_calls_the_model(monkeypatch):
    called = []
    monkeypatch.setattr(ss, "_ask_model", lambda *a, **k: called.append(1) or "nope")
    assert sr.render_for_speech(LONG, tier="full") == LONG
    assert not called


def test_headline_is_bounded_to_its_word_budget(monkeypatch):
    monkeypatch.setattr(ss, "_ask_model", lambda *a, **k: "word " * 200)
    out = sr.render_for_speech(LONG, tier="headline")
    assert len(out.split()) <= sr.TIERS["headline"].max_words


def test_headline_uses_clean_model_output(monkeypatch):
    monkeypatch.setattr(ss, "_ask_model", lambda *a, **k: "Rebuild done, nothing changed.")
    assert sr.render_for_speech(LONG, tier="headline") == "Rebuild done, nothing changed."


def test_invented_number_is_rejected_at_headline(monkeypatch):
    monkeypatch.setattr(ss, "_ask_model", lambda *a, **k: "Rebuild took 12 minutes.")
    out = sr.render_for_speech(LONG, tier="headline")
    assert "12" not in out


def test_mode_mapping_read_is_verbatim_and_conversation_is_short():
    assert sr.tier_for_mode("read") == "full"
    assert sr.tier_for_mode("read-aloud") == "full"
    assert sr.tier_for_mode("conversation") == "headline"
    assert sr.tier_for_mode("auto") == sr.DEFAULT_TIER


def test_unknown_mode_falls_back_to_default_tier():
    assert sr.tier_for_mode("banana") == sr.DEFAULT_TIER


def test_explicit_tier_beats_mode(monkeypatch):
    monkeypatch.setattr(ss, "_ask_model", lambda *a, **k: "Rebuild done.")
    out = sr.render_for_speech(LONG, tier="headline", mode="read")
    assert out == "Rebuild done."


def test_config_tier_is_honoured(monkeypatch):
    monkeypatch.setattr(sr, "_config_tier", lambda: "full")
    assert sr.render_for_speech(LONG, mode="auto") == LONG


def test_kill_switch_speaks_verbatim(monkeypatch):
    monkeypatch.setenv("HERMES_TTS_SPOKEN_SUMMARY", "0")
    assert sr.render_for_speech(LONG, tier="headline") == LONG


def test_render_never_raises_and_degrades_to_extractive(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("summariser exploded")

    monkeypatch.setattr(ss, "summarize_for_speech", boom)
    out = sr.render_for_speech(LONG, tier="headline")
    assert out and len(out.split()) <= sr.TIERS["headline"].max_words


def test_word_budget_reports_verbatim_length_under_the_gate():
    assert sr.spoken_word_budget(SHORT, tier="headline") == len(SHORT.split())
    assert sr.spoken_word_budget(LONG, tier="headline") == sr.TIERS["headline"].max_words
