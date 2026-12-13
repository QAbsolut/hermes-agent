"""Unit tests for spoken controls and adaptive endpointing (pure text, no audio, no config I/O)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from speech import voice_mode_transcript as vt


_REAL_LOAD = vt._load_voice_controls


@pytest.fixture(autouse=True)
def _fixed_vocabulary(monkeypatch):
    """Keep the default vocabulary in play without reading the user's config.yaml."""
    monkeypatch.setattr(vt, "_load_voice_controls", lambda: dict(vt.DEFAULT_VOICE_CONTROLS))


@pytest.mark.parametrize("utterance,command", [
    ("shorter", "shorter"),
    ("Shorter.", "shorter"),
    ("  be shorter  ", "shorter"),
    ("just the headline", "shorter"),
    ("read the rest", "rest"),
    ("The rest.", "rest"),
    ("say that again", "repeat"),
    ("read it all", "detail"),
])
def test_exact_controls_are_recognised(utterance, command):
    assert vt.voice_control_command(utterance) == command


@pytest.mark.parametrize("utterance", [
    "shorter version of the report please",
    "can you make the summary shorter, and tell me why",
    "read the rest of the api docs",
    "",
    "   ",
])
def test_a_sentence_containing_a_control_is_not_a_control(utterance):
    """The strict whole-utterance rule is what keeps a normal request from being swallowed."""
    assert vt.voice_control_command(utterance) is None


def test_disabled_vocabulary_recognises_nothing(monkeypatch):
    monkeypatch.setattr(vt, "_load_voice_controls", dict)
    assert vt.voice_control_command("shorter") is None


def test_config_mapping_extends_the_defaults(monkeypatch):
    monkeypatch.setattr(vt, "_voice_config", lambda: {"control_phrases": {"briefly": "shorter"}})
    controls = _REAL_LOAD()
    assert controls["briefly"] == "shorter"
    assert controls["shorter"] == "shorter", "a mapping extends, it does not replace"


def test_config_false_disables_controls(monkeypatch):
    monkeypatch.setattr(vt, "_voice_config", lambda: {"control_phrases": False})
    assert _REAL_LOAD() == {}


def test_config_list_restricts_the_vocabulary(monkeypatch):
    monkeypatch.setattr(vt, "_voice_config", lambda: {"control_phrases": ["read the rest"]})
    assert _REAL_LOAD() == {"read the rest": "rest"}


# -- adaptive endpointing ---------------------------------------------------

def test_short_utterance_gets_the_fast_band():
    assert vt.endpoint_silence_seconds("stop", short_s=0.8, long_s=2.2, long_words=8) == 0.8


def test_long_utterance_gets_the_patient_band():
    partial = "check whether the vault ingest pipeline finished and then summarise the failures"
    assert vt.endpoint_silence_seconds(partial, short_s=0.8, long_s=2.2, long_words=8) == 2.2


def test_exactly_at_the_threshold_switches_to_long():
    partial = "one two three four five six seven eight"
    assert vt.endpoint_silence_seconds(partial, short_s=0.8, long_s=2.2, long_words=8) == 2.2


def test_empty_partial_keeps_the_fast_band():
    assert vt.endpoint_silence_seconds("", short_s=0.8, long_s=2.2, long_words=8) == 0.8
