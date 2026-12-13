"""Pluggable speech detection for the live recorder (endpointing).

Hermes' interactive loop decided "is this block speech" by comparing one block's RMS against a
fixed ``voice.silence_threshold``. That works in a quiet room and fails as soon as the noise
floor moves: measured on a loudness-normalised 5.9 s TTS file, the absolute-RMS rule called 93%
of blocks speech — pauses included — while Silero called 38%, which is what the file actually
contains. On a noisy copy of the same file the gap stayed (95% vs 75%) and on pure digital
silence neither fired.

Silero is what this user's telephony stack uses, and it costs almost nothing here: measured
0.08 ms per 96 ms window (RTF 0.0008) on one CPU thread. So the model is the better default, and
the energy rule stays as the fallback for a host without onnxruntime or the model file — a VAD
engine must never be the reason voice mode fails to start.

The interface is deliberately small: ``is_speech(block) -> bool`` over int16 blocks of any size.
Silero needs 1536-sample windows at 16 kHz, so the detector buffers and holds its last decision
for the blocks in between; that is invisible to the recorder.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)

SILERO_WINDOW = 1536  # samples at 16 kHz that this ONNX build consumes per call
SILERO_STATE_SHAPE = (2, 1, 128)
DEFAULT_MODEL = "~/.hermes/models/silero_vad.onnx"
DEFAULT_THRESHOLD = 0.5


class SpeechDetector(Protocol):
    name: str
    threshold: float

    def is_speech(self, block) -> bool: ...


class EnergyDetector:
    """The historical rule: one block's RMS above a fixed threshold."""

    name = "energy"

    def __init__(self, threshold: float = 200.0):
        self.threshold = float(threshold)

    def is_speech(self, block) -> bool:
        n = len(block)
        if not n:
            return False
        # int16 blocks: RMS without numpy, so this never becomes the reason numpy is required.
        total = 0
        for value in block:
            total += int(value) * int(value)
        return (total / n) ** 0.5 > self.threshold


class SileroDetector:
    """Silero VAD (ONNX) over 16 kHz int16 blocks, holding the last decision between windows."""

    name = "silero"

    def __init__(self, model_path: str, threshold: float = DEFAULT_THRESHOLD, sample_rate: int = 16000):
        import numpy as np
        import onnxruntime as ort

        self._np = np
        self.threshold = float(threshold)
        self.sample_rate = int(sample_rate)
        opts = ort.SessionOptions()
        # One thread: the live loop is real-time and this must not contend with the agent.
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(Path(model_path).expanduser()), sess_options=opts, providers=["CPUExecutionProvider"])
        self._state = np.zeros(SILERO_STATE_SHAPE, dtype=np.float32)
        self._sr = np.array(self.sample_rate, dtype=np.int64)
        self._buffer = np.zeros(0, dtype=np.int16)
        self._last = False

    def is_speech(self, block) -> bool:
        np = self._np
        if not len(block):
            return self._last
        self._buffer = np.concatenate([self._buffer, np.asarray(block, dtype=np.int16)])
        while len(self._buffer) >= SILERO_WINDOW:
            window = self._buffer[:SILERO_WINDOW].astype(np.float32) / 32768.0
            self._buffer = self._buffer[SILERO_WINDOW:]
            out, self._state = self._session.run(
                None, {"input": window[None, :], "state": self._state, "sr": self._sr})
            probability = float(np.asarray(out).ravel()[0])
            self._last = probability > self.threshold
        return self._last

    def reset(self) -> None:
        self._state = self._np.zeros(SILERO_STATE_SHAPE, dtype=self._np.float32)
        self._buffer = self._np.zeros(0, dtype=self._np.int16)
        self._last = False


def make_detector(config: Optional[dict[str, Any]] = None) -> SpeechDetector:
    """Build the detector named by ``voice.vad.engine`` (``silero`` | ``energy``).

    Defaults to silero and degrades to the energy rule whenever the model or onnxruntime is
    unavailable — a missing optional dependency must never take voice mode down.
    """
    cfg = config if isinstance(config, dict) else {}
    raw_vad = cfg.get("vad")
    vad_cfg: dict[str, Any] = raw_vad if isinstance(raw_vad, dict) else {}
    engine = str(vad_cfg.get("engine") or "silero").strip().lower()
    threshold = vad_cfg.get("threshold")
    energy_threshold = cfg.get("silence_threshold", 200)

    if engine == "energy":
        return EnergyDetector(float(threshold or energy_threshold or 200))

    model_path = os.path.expanduser(str(vad_cfg.get("model") or DEFAULT_MODEL))
    if not os.path.isfile(model_path):
        logger.info("silero VAD model missing at %s; using the energy rule", model_path)
        return EnergyDetector(float(energy_threshold or 200))
    try:
        return SileroDetector(model_path, float(threshold or DEFAULT_THRESHOLD))
    except Exception as exc:  # health: allow BLE001 -- an optional engine must never be fatal
        logger.info("silero VAD unavailable (%s); using the energy rule", exc)
        return EnergyDetector(float(energy_threshold or 200))
