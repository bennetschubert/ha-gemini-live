"""Tests for the minimal numpy-based Voice ID (speaker_id) module."""

from __future__ import annotations

import io
from pathlib import Path
import wave

import numpy as np
import pytest

from custom_components.gemini_live.speaker_id import (
    SAMPLE_RATE,
    VoiceProfileStore,
    read_wav_pcm_16k,
)


def _synth_voice_pcm(f0_hz: float, *, duration_s: float = 1.0, formant_hz: float = 500.0) -> bytes:
    """Synthesize a simple harmonic+formant 16 kHz mono s16le PCM signal."""
    t = np.arange(int(SAMPLE_RATE * duration_s), dtype=np.float32) / SAMPLE_RATE
    signal = np.zeros_like(t)
    for k in range(1, 10):
        freq = f0_hz * k
        amp = np.exp(-0.5 * ((freq - formant_hz) / 350.0) ** 2) / k
        signal += amp * np.sin(2.0 * np.pi * freq * t)
    signal = signal / max(float(np.max(np.abs(signal))), 1e-6) * 0.4
    return (signal * 32767.0).astype(np.int16).tobytes()


def _wrap_wav(pcm: bytes, *, rate: int = SAMPLE_RATE, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def test_enroll_and_identify_distinct_speakers(tmp_path: Path) -> None:
    store = VoiceProfileStore(tmp_path / "profiles.json")
    bennet_pcm = _synth_voice_pcm(120.0, formant_hz=450.0)
    chris_pcm = _synth_voice_pcm(230.0, formant_hz=900.0)

    res_b = store.enroll_pcm("Bennet", bennet_pcm)
    res_c = store.enroll_pcm("Christiane", chris_pcm)
    assert res_b["name"] == "Bennet"
    assert res_c["name"] == "Christiane"
    assert store.list_profiles() == ["Bennet", "Christiane"]

    match_b = store.identify(_synth_voice_pcm(122.0, formant_hz=460.0))
    assert match_b is not None
    assert match_b.name == "Bennet"

    match_c = store.identify(_synth_voice_pcm(228.0, formant_hz=880.0))
    assert match_c is not None
    assert match_c.name == "Christiane"

    # Reload from disk into a fresh store instance
    reloaded = VoiceProfileStore(tmp_path / "profiles.json")
    assert reloaded.list_profiles() == ["Bennet", "Christiane"]
    assert reloaded.identify(_synth_voice_pcm(120.0, formant_hz=450.0)) is not None

    assert reloaded.remove_profile("Bennet") is True
    assert reloaded.remove_profile("Bennet") is False
    assert reloaded.list_profiles() == ["Christiane"]


def test_identify_returns_none_for_empty_or_silent(tmp_path: Path) -> None:
    store = VoiceProfileStore(tmp_path / "profiles.json")
    assert store.identify(_synth_voice_pcm(120.0)) is None

    store.enroll_pcm("Bennet", _synth_voice_pcm(120.0))
    silent = b"\x00\x00" * 8000
    assert store.identify(silent) is None
    assert store.identify(b"\x00\x00" * 100) is None


def test_read_wav_pcm_16k_validates_format() -> None:
    pcm = _synth_voice_pcm(130.0, duration_s=0.3)
    assert read_wav_pcm_16k(_wrap_wav(pcm)) == pcm
    with pytest.raises(ValueError):
        read_wav_pcm_16k(_wrap_wav(pcm, rate=8000))


def test_f0_does_not_stick_to_min_lag_boundary(tmp_path: Path) -> None:
    """Low-level/noisy 110 Hz speech must not hit MAX_F0_HZ (16000/min_lag) on zero-lag skirt."""
    store = VoiceProfileStore(tmp_path / "profiles.json")
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    # 110 Hz fundamental with slow envelope / low-frequency tilt (which creates a wide corr[0] skirt)
    sig = 0.015 * np.sin(2.0 * np.pi * 110.0 * t) + 0.02 * np.sin(2.0 * np.pi * 35.0 * t)
    pcm = (sig * 32767.0).astype(np.int16).tobytes()
    res = store.enroll_pcm("Bennet", pcm)
    assert res["median_f0"] is None or res["median_f0"] < 200.0

    diag = store.score_pcm(pcm)
    assert diag["active"] is True
    assert "Bennet" in diag["scores"]
