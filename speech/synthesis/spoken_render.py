"""One spoken-rendering policy for every voice surface (desktop, CLI, gateway).

The bug this module exists to prevent: each surface decided for itself how much of a reply to
read, so the desktop session and the CLI read a 1,200-character answer aloud in full (51 s of
audio measured) while only the messaging-platform path compressed it. A spoken rendering is a
*policy* decision, and it belongs in one place with one name.

Tiers
-----
``headline``  ~20 words — the verdict plus one consequence. The default for auto-speak: a
              conversational reply should cost the ear a sentence, not a page.
``brief``     ~50 words — headline plus the load-bearing detail. Used when the reply is a
              status or a result the user asked for.
``full``      verbatim (cleaned by the caller) — only for an explicit "read this aloud" or when
              the user asks the assistant to expand.

A reply shorter than the tier's gate is spoken verbatim: summarising "all nine stacks are green"
is pure loss, and the gate is what keeps the layer from paying a model call per sentence.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from contextlib import suppress
from typing import Optional

from speech.synthesis import spoken_summary

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tier:
    name: str
    max_words: int
    gate_chars: int
    deadline_s: float = spoken_summary.DEADLINE_S


TIERS: dict[str, Tier] = {
    "headline": Tier(name="headline", max_words=20, gate_chars=120, deadline_s=2.5),
    "brief": Tier(name="brief", max_words=50, gate_chars=400),
    "full": Tier(name="full", max_words=0, gate_chars=0),  # 0 words / 0 gate = never summarise
}

DEFAULT_TIER = "headline"

#: ``mode`` values a surface can pass. ``read`` is an explicit user request ("read this
#: aloud"), so it is never compressed; ``conversation`` is the duplex loop, which answers
#: short by default.
_MODE_TIERS = {
    "read": "full",
    "read-aloud": "full",
    "conversation": "headline",
    "voice-conversation": "headline",
    "auto": None,
}


def _config_tier() -> Optional[str]:
    """``voice.spoken_tier`` from config.yaml, or None when unset/malformed."""
    with suppress(Exception):
        from hermes_cli.config import load_config

        voice_cfg = load_config().get("voice", {})
        if isinstance(voice_cfg, dict):
            value = voice_cfg.get("spoken_tier")
            if isinstance(value, str) and value.strip().lower() in TIERS:
                return value.strip().lower()
    return None


def tier_for_mode(mode: Optional[str]) -> str:
    """Resolve a surface's intent (``read`` / ``conversation`` / ``auto``) to a tier name."""
    if mode:
        mapped = _MODE_TIERS.get(str(mode).strip().lower())
        if mapped:
            return mapped
        if str(mode).strip().lower() in TIERS:  # an explicit tier wins over a mode
            return str(mode).strip().lower()
    return _config_tier() or DEFAULT_TIER


def render_for_speech(
    text: str,
    *,
    tier: Optional[str] = None,
    mode: Optional[str] = None,
    deadline_s: Optional[float] = None,
) -> str:
    """The text to speak for *text* under the resolved tier.

    Never raises: any failure degrades to the extractive fallback, then to the raw text. A
    rendering problem must never cost the caller its reply.
    """
    if not text:
        return text
    name = (tier or "").strip().lower()
    if name not in TIERS:
        name = tier_for_mode(mode)
    spec = TIERS[name]
    if spec.name == "full":
        return text
    try:
        return spoken_summary.summarize_for_speech(
            text,
            spec.deadline_s if deadline_s is None else deadline_s,
            max_words=spec.max_words,
            gate_chars=spec.gate_chars,
        )
    except Exception as exc:  # health: allow BLE001 -- rendering must never break speech
        logger.info("spoken render failed (%s); speaking extractive", exc)
        try:
            return spoken_summary.extractive_summary(text, max_words=spec.max_words)
        except Exception:  # health: allow BLE001 -- last resort is the untouched text
            return text


def spoken_word_budget(text: str, tier: Optional[str] = None, mode: Optional[str] = None) -> int:
    """Words the resolved tier allows for *text*: its own length when it will be verbatim."""
    name = (tier or "").strip().lower()
    if name not in TIERS:
        name = tier_for_mode(mode)
    spec = TIERS[name]
    if spec.name == "full" or len(text) <= spec.gate_chars:
        return len(text.split())
    return spec.max_words
