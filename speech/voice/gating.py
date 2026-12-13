"""Presence gating for speech: don't talk into a call, don't talk to a locked session.

The presence service (``hermes-presence``, loopback ``:8734``) fuses the camera, PipeWire mic
capture, logind and Hermes' own message store into one JSON document. Two of its signals are
usable for speech *today*, because they do not depend on the camera at all:

- ``in_call``      — a non-Hermes app is capturing the microphone. Speaking over a call is the
  one interruption with no upside; Hermes' own capture is already in the service's mic-ignore
  list, so voice mode cannot trip it.
- ``session_locked`` — nobody is at the desk, so there is no one to hear the reply.

What is deliberately NOT used here: ``presence``/``identity`` (the camera may be absent or the
lens covered, and no face is enrolled yet) and ``desktop_idle_s`` (null on this host). Quiet
hours and "away" stay unwired until those signals are real — a half-wired away-check that
reports ``unknown`` would silence the assistant at random, which is worse than not having it.

Failure policy is fail-OPEN: an unreachable or slow service never blocks speech. The gate may
only suppress when the service positively says "in a call" or "locked".
"""
from __future__ import annotations

import json
import logging
import urllib.request
from typing import Optional

logger = logging.getLogger(__name__)

PRESENCE_URL = "http://127.0.0.1:8734/state"
DEFAULT_TIMEOUT_S = 0.4


def presence_state(timeout_s: float = DEFAULT_TIMEOUT_S) -> Optional[dict]:
    """The presence state document, or None when the service is not answering."""
    try:
        with urllib.request.urlopen(PRESENCE_URL, timeout=timeout_s) as response:
            data = json.loads(response.read(200_000))
        return data if isinstance(data, dict) else None
    except Exception as exc:  # health: allow BLE001 -- an absent sensor is not an error
        logger.debug("presence unavailable: %s", exc)
        return None


def speech_blocked_reason(timeout_s: float = DEFAULT_TIMEOUT_S) -> Optional[str]:
    """``"in_call"`` / ``"locked"`` when speech should be suppressed now, else None.

    Only a positive report blocks: unknown, covered lens, low light and an unreachable service
    all return None, because silence-by-accident is the worse failure for a voice interface.
    """
    state = presence_state(timeout_s)
    if not state:
        return None
    if state.get("in_call") is True:
        return "in_call"
    if state.get("session_locked") is True:
        return "locked"
    return None


def should_speak(
    *, mode: Optional[str] = None, respect: bool = True, timeout_s: float = DEFAULT_TIMEOUT_S
) -> bool:
    """True when speech may play now.

    ``mode="read"`` / ``"read-aloud"`` is an explicit user request and always plays: the user
    asked for this audio, so presence must not override the click.
    """
    if not respect:
        return True
    if str(mode or "").strip().lower() in {"read", "read-aloud"}:
        return True
    return speech_blocked_reason(timeout_s) is None
