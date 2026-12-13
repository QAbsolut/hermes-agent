"""Pure-text helpers for voice mode: Whisper hallucination filter, voice-chat
stop phrases, and the TTS self-echo guard. No audio dependencies."""

import difflib
import re
from contextlib import suppress
from typing import Optional


def _voice_config() -> dict:
    """``voice`` section of config.yaml, or ``{}`` when missing, malformed, or the
    config system can't be imported (broken config mid-install)."""
    with suppress(Exception):
        from hermes_cli.config import load_config
        voice_cfg = load_config().get("voice", {})
        return voice_cfg if isinstance(voice_cfg, dict) else {}
    return {}


# Whisper commonly hallucinates these phrases on silent/near-silent audio
# (matched with trailing '.'/'!' stripped, so the bare form suffices).
WHISPER_HALLUCINATIONS = {
    "thank you", "thanks for watching", "subscribe to my channel", "like and subscribe",
    "please subscribe", "thank you for watching", "bye", "you", "the end",
    # Non-English hallucinations (common on silence)
    "продолжение следует", "sous-titres", "sous-titres réalisés par la communauté d'amara.org",
    "sottotitoli creati dalla comunità amara.org", "untertitel von stephanie geiges",
    "amara.org", "www.mooji.org", "ご視聴ありがとうございました",
}

# Repetitive hallucinations (e.g. "Thank you. Thank you. Thank you.")
_HALLUCINATION_REPEAT_RE = re.compile(r'^(?:thank you|thanks|bye|you|ok|okay|the end|\.|\s|,|!)+$',
                                      flags=re.IGNORECASE)


def is_whisper_hallucination(transcript: str) -> bool:
    """Check if a transcript is a known Whisper hallucination on silence."""
    cleaned = transcript.strip().lower()
    return (not cleaned or cleaned.rstrip('.!') in WHISPER_HALLUCINATIONS
            or bool(_HALLUCINATION_REPEAT_RE.match(cleaned)))


DEFAULT_VOICE_STOP_PHRASES = ("stop",)


def _load_voice_stop_phrases() -> tuple:
    """Configured ``voice.stop_phrases`` (default ``("stop",)``); an empty tuple disables
    the feature. Malformed config (dict, list of non-strings) falls back to the default
    rather than crashing the voice loop."""
    with suppress(Exception):
        raw = _voice_config().get("stop_phrases", DEFAULT_VOICE_STOP_PHRASES)
        if isinstance(raw, str):
            raw = [raw]
        if isinstance(raw, (list, tuple)):
            return tuple(str(p).strip().lower() for p in raw if isinstance(p, (str, int, float)) and str(p).strip())
    return DEFAULT_VOICE_STOP_PHRASES


def is_voice_stop_phrase(transcript: str, stop_phrases: Optional[tuple] = None) -> bool:
    """True when *transcript* is EXACTLY a configured stop phrase. Deliberately strict: the whole
    utterance — lowercased, surrounding punctuation stripped — must equal a phrase, so "stop doing
    that and try again" still reaches the agent. ``voice.stop_phrases: []`` disables."""
    cleaned = transcript.strip().lower().strip(".,!?;: \t\n\"'") if transcript else ""
    return bool(cleaned) and cleaned in (_load_voice_stop_phrases() if stop_phrases is None else stop_phrases)


# ---------------------------------------------------------------------------
# Spoken controls: the voice layer's own command vocabulary.
#
# These are NOT messages to the agent. They steer how the *interface* speaks, so they are
# intercepted before the transcript becomes a turn — exactly like a stop phrase, and with the
# same deliberately strict whole-utterance match. "shorter" is a control; "shorter version of
# that report" is a turn.
#
# The point is that verbosity becomes something the user can operate without a keyboard: ask
# once, and the next reply obeys. Every shipped assistant exposes this (Alexa's Brief Mode,
# Gemini's length controls) because a single fixed spoken length is wrong for both a status
# line and a business decision.
# ---------------------------------------------------------------------------

#: command -> what the voice layer should do with its own rendering
#:   ``shorter``  speak subsequent replies at the headline tier
#:   ``detail``   speak subsequent replies in full
#:   ``repeat``   re-speak the text that was just spoken
#:   ``rest``     speak the full text behind a shortened reply
DEFAULT_VOICE_CONTROLS: dict[str, str] = {
    "shorter": "shorter",
    "be shorter": "shorter",
    "shorter please": "shorter",
    "just the headline": "shorter",
    "headline only": "shorter",
    "more detail": "detail",
    "full detail": "detail",
    "explain fully": "detail",
    "read it all": "detail",
    "say that again": "repeat",
    "repeat that": "repeat",
    "read the rest": "rest",
    "read the rest of it": "rest",
    "the rest": "rest",
}


def _load_voice_controls() -> dict[str, str]:
    """Configured ``voice.control_phrases`` merged over the defaults.

    A mapping of phrase -> command extends or overrides the built-in vocabulary; a list
    restricts it to those phrases with their default command when known; ``[]`` (or
    ``control_phrases: false``) disables spoken controls entirely.
    """
    with suppress(Exception):
        raw = _voice_config().get("control_phrases", None)
        if raw is False:
            return {}
        if isinstance(raw, str):
            raw = [raw]
        if isinstance(raw, dict):
            merged = dict(DEFAULT_VOICE_CONTROLS)
            for phrase, command in raw.items():
                if isinstance(command, str) and command.strip().lower() in {"shorter", "detail", "repeat", "rest"}:
                    merged[str(phrase).strip().lower()] = command.strip().lower()
            return merged
        if isinstance(raw, (list, tuple)):
            wanted = {str(p).strip().lower() for p in raw if isinstance(p, str) and p.strip()}
            return {phrase: cmd for phrase, cmd in DEFAULT_VOICE_CONTROLS.items() if phrase in wanted}
    return dict(DEFAULT_VOICE_CONTROLS)


def voice_control_command(transcript: str, controls: Optional[dict[str, str]] = None) -> Optional[str]:
    """The control command *transcript* asks for, or None.

    Whole-utterance match only, so a normal request that merely contains "shorter" still
    reaches the agent.
    """
    cleaned = transcript.strip().lower().strip(".,!?;: \t\n\"'") if transcript else ""
    if not cleaned:
        return None
    return (_load_voice_controls() if controls is None else controls).get(cleaned)


def endpoint_silence_seconds(
    partial: str, *, short_s: float, long_s: float, long_words: int
) -> float:
    """Adaptive end-of-utterance silence: short command commits fast, long request gets room.

    A single fixed silence window is a compromise that serves neither end: shipped assistants sit
    near 500 ms for a command, but published work on personal assistants found a 500 ms window cut
    off 36% of complex utterances (Arsikere 2014), and 1–2.5 s is the band for long free-form
    speech. Word count is the cheapest available signal (live STT partials), so it picks the band.
    """
    words = len((partial or "").split())
    return float(long_s) if words >= int(long_words) else float(short_s)


# Similarity ratio (difflib.SequenceMatcher) above which a playback-phase barge transcript
# is treated as a self-capture of Hermes' own TTS: the full-duplex listener has no echo
# cancellation, so speaker bleed can be transcribed near-verbatim (TTS -> STT -> TTS loop).
DEFAULT_TTS_ECHO_SIMILARITY_THRESHOLD = 0.6

# Minimum normalized-transcript length before the sliding-window fallback runs. Below
# this a genuine one-word barge-in ("yes") landing verbatim inside a longer reply would
# score a trivial 1.0; a real self-capture spans pre-roll plus time-to-silence, so it is longer.
# See #75792.
MIN_FRAGMENT_LENGTH_FOR_ECHO = 10


def _normalize_for_echo_compare(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_tts_echo(transcript: str, spoken_text: str,
                threshold: float = DEFAULT_TTS_ECHO_SIMILARITY_THRESHOLD) -> bool:
    """True when *transcript* looks like a self-capture of *spoken_text*. Character-level similarity
    (language-agnostic): a genuine interjection rarely matches Hermes' own words, so a high ratio signals
    speaker-bleed (fail-closed guard for the playback-phase listener). Playback capture spans only pre-roll
    plus time-to-silence, so for long replies the transcript is a FRAGMENT and the whole-string ratio dilutes
    toward 0; when it misses, a transcript-sized window slides across `spoken_text`. Transcripts shorter than
    `MIN_FRAGMENT_LENGTH_FOR_ECHO` skip the fallback (a short interjection trivially matches a short window)."""
    a, b = _normalize_for_echo_compare(transcript or ""), _normalize_for_echo_compare(spoken_text or "")
    if not a or not b:
        return False

    def _similar(x: str, y: str) -> bool:
        return difflib.SequenceMatcher(None, x, y).ratio() >= threshold

    if _similar(a, b):
        return True
    if len(a) < MIN_FRAGMENT_LENGTH_FOR_ECHO or len(a) >= len(b):
        return False
    return any(_similar(a, b[start : start + len(a)]) for start in range(len(b) - len(a) + 1))


def voice_stop_hint() -> str:
    """One-line 'Say "stop" to end the voice chat.' hint for voice-mode start, using the first
    ``voice.stop_phrases`` entry ("" when disabled). Every surface announcing voice-mode start
    (CLI, TUI, desktop) uses this one owner instead of hardcoding the wording."""
    phrases = _load_voice_stop_phrases()
    return f'Say "{phrases[0]}" to end the voice chat.' if phrases else ""
