"""Unit tests for the pluggable speech detector (energy always; silero only when installed)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from speech.voice import vad


class FakeBlock:
    """Minimal int16 block: a list, so EnergyDetector's stdlib path is exercised."""

    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)


def test_energy_detector_separates_silence_from_signal():
    det = vad.EnergyDetector(threshold=200)
    assert not det.is_speech(FakeBlock([0] * 480))
    assert not det.is_speech(FakeBlock([10] * 480))
    assert det.is_speech(FakeBlock([5000] * 480))


def test_energy_detector_handles_an_empty_block():
    assert vad.EnergyDetector().is_speech(FakeBlock([])) is False


def test_factory_honours_an_explicit_energy_engine():
    det = vad.make_detector({"vad": {"engine": "energy"}, "silence_threshold": 300})
    assert det.name == "energy"
    assert det.threshold == 300


def test_factory_falls_back_when_the_model_is_missing(monkeypatch):
    """A missing optional model must never take voice mode down."""
    monkeypatch.setattr(vad, "DEFAULT_MODEL", "/nonexistent/silero_vad.onnx")
    det = vad.make_detector({"silence_threshold": 250})
    assert det.name == "energy"
    assert det.threshold == 250


def test_factory_falls_back_when_onnxruntime_is_absent(monkeypatch, tmp_path):
    model = tmp_path / "silero_vad.onnx"
    model.write_bytes(b"not-a-model")
    monkeypatch.setattr(vad, "DEFAULT_MODEL", str(model))
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # import raises
    det = vad.make_detector({"silence_threshold": 175})
    assert det.name == "energy"
    assert det.threshold == 175


def test_silero_detector_requires_onnxruntime(monkeypatch, tmp_path):
    """Silero is an optional engine: without onnxruntime its construction must fail cleanly so
    the factory can fall back (the factory test above covers the fallback itself)."""
    model = tmp_path / "silero_vad.onnx"
    model.write_bytes(b"not-a-model")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(Exception):
        vad.SileroDetector(str(model))
