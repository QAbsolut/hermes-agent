"""The spoken-register hint: only on voice turns, only on the returned copy."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import voice_turn_route as vr

PROMPT = "You are Hermes."


class Agent:
    def __init__(self, pending=True):
        self._voice_turn_pending = pending
        self._cached_system_prompt = PROMPT


@pytest.fixture(autouse=True)
def _passthrough_route(monkeypatch):
    """Route binding is not what these tests are about; keep them offline and pure."""
    monkeypatch.setattr(vr, "_bind_voice_route", lambda agent, messages, prompt: prompt)
    monkeypatch.delenv(vr.SPOKEN_REGISTER_ENV, raising=False)


def test_hint_is_added_to_a_voice_turn():
    out = vr.begin_voice_turn_route(Agent(), [], PROMPT)
    assert out.startswith(PROMPT)
    assert vr.SPOKEN_REGISTER_HINT in out


def test_plain_turn_is_untouched():
    out = vr.begin_voice_turn_route(Agent(pending=False), [], PROMPT)
    assert out == PROMPT


def test_cached_prompt_is_never_mutated():
    agent = Agent()
    vr.begin_voice_turn_route(agent, [], PROMPT)
    assert agent._cached_system_prompt == PROMPT, "the cache is reused by later (non-voice) turns"


def test_hint_is_not_duplicated():
    once = vr._with_spoken_register(PROMPT)
    assert vr._with_spoken_register(once) == once


def test_kill_switch_by_env(monkeypatch):
    monkeypatch.setenv(vr.SPOKEN_REGISTER_ENV, "0")
    assert vr.begin_voice_turn_route(Agent(), [], PROMPT) == PROMPT


def test_disabled_in_config(monkeypatch):
    monkeypatch.setattr(vr, "_spoken_register_enabled", lambda: False)
    assert vr.begin_voice_turn_route(Agent(), [], PROMPT) == PROMPT


def test_non_string_prompt_is_passed_through():
    sentinel = object()
    assert vr._with_spoken_register(sentinel) is sentinel


def test_flag_is_consumed_once():
    agent = Agent()
    vr.begin_voice_turn_route(agent, [], PROMPT)
    assert agent._voice_turn_pending is False
    assert vr.begin_voice_turn_route(agent, [], PROMPT) == PROMPT


def test_hint_tells_the_model_where_detail_goes():
    """The contract that makes speech useful: verdict for the ear, record on screen."""
    assert "read aloud" in vr.SPOKEN_REGISTER_HINT
    assert "Details" in vr.SPOKEN_REGISTER_HINT
    assert "never read out" in vr.SPOKEN_REGISTER_HINT.lower()
