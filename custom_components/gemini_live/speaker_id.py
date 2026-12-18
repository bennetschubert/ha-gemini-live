"""Minimal, dependency-free (numpy-only) speaker identification for 16 kHz PCM audio."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import logging
from pathlib import Path
from typing import Any
import wave

import numpy as np

_LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 16000
FRAME_SAMPLES = 400  # 25 ms at 16 kHz
HOP_SAMPLES = 160  # 10 ms at 16 kHz
MIN_ACTIVE_FRAMES = 15  # 150 ms of active speech
N_FFT = 512
N_MELS = 24
N_MFCC = 16
MIN_FREQ_HZ = 80.0
MAX_FREQ_HZ = 7600.0
DEFAULT_SIMILARITY_THRESHOLD = 0.50
DEFAULT_MARGIN_THRESHOLD = 0.05
MIN_F0_HZ = 70.0
MAX_F0_HZ = 280.0


@dataclass(slots=True, frozen=True)
class SpeakerMatch:
    """Result of identifying a speaker from a PCM audio buffer."""

    name: str
    confidence: float
    margin: float
    median_f0_hz: float | None = None


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _build_mel_filterbank() -> np.ndarray:
    mel_points = np.linspace(_hz_to_mel(MIN_FREQ_HZ), _hz_to_mel(MAX_FREQ_HZ), N_MELS + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((N_FFT + 1) * hz_points / SAMPLE_RATE).astype(int)
    fbank = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fbank[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fbank[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fbank


def _build_dct_matrix() -> np.ndarray:
    n = np.arange(N_MELS, dtype=np.float32)
    k = np.arange(1, N_MFCC + 1, dtype=np.float32)[:, None]
    return np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * N_MELS)) * np.sqrt(2.0 / N_MELS)


_MEL_FBANK = _build_mel_filterbank()
_DCT_MATRIX = _build_dct_matrix()
_HAMMING = np.hamming(FRAME_SAMPLES).astype(np.float32)


def _estimate_frame_f0(frame: np.ndarray) -> float | None:
    """Estimate fundamental frequency (Hz) via normalized autocorrelation."""
    centered = frame - float(np.mean(frame))
    energy = float(np.dot(centered, centered))
    if energy <= 1e-6:
        return None
    min_lag = int(SAMPLE_RATE / MAX_F0_HZ)
    max_lag = int(SAMPLE_RATE / MIN_F0_HZ)
    if max_lag >= len(centered):
        return None
    corr = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
    if corr[0] <= 0.0:
        return None
    norm_corr = corr[min_lag : max_lag + 1] / corr[0]
    if len(norm_corr) < 3:
        return None
    # Require a true local maximum so the zero-lag autocorrelation skirt at min_lag is never picked
    peaks = np.where((norm_corr[1:-1] > norm_corr[:-2]) & (norm_corr[1:-1] >= norm_corr[2:]))[0] + 1
    if len(peaks) == 0:
        return None
    best_idx = int(peaks[int(np.argmax(norm_corr[peaks]))])
    if norm_corr[best_idx] < 0.45:
        return None
    return float(SAMPLE_RATE / (min_lag + best_idx))


def extract_voice_features(pcm_16k: bytes) -> tuple[np.ndarray, float | None] | None:
    """Extract a normalized 15-dim vocal-tract embedding and median F0 from 16 kHz mono s16le PCM."""
    usable_len = (len(pcm_16k) // 2) * 2
    if usable_len < FRAME_SAMPLES * 2:
        return None
    samples = np.frombuffer(pcm_16k[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
    if len(samples) < FRAME_SAMPLES:
        return None

    num_frames = 1 + (len(samples) - FRAME_SAMPLES) // HOP_SAMPLES
    if num_frames < MIN_ACTIVE_FRAMES:
        return None

    idx = np.arange(FRAME_SAMPLES)[None, :] + np.arange(num_frames)[:, None] * HOP_SAMPLES
    frames = samples[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    p90 = float(np.percentile(rms, 90))
    threshold = max(0.0008, 0.25 * p90)
    active_mask = rms >= threshold
    active_frames = frames[active_mask]
    if len(active_frames) < MIN_ACTIVE_FRAMES:
        return None

    # Pre-emphasis + Hamming window -> power spectrum -> Mel log-energies -> MFCC c1..c16
    emphasized = np.empty_like(active_frames)
    emphasized[:, 0] = active_frames[:, 0]
    emphasized[:, 1:] = active_frames[:, 1:] - 0.97 * active_frames[:, :-1]
    windowed = emphasized * _HAMMING[None, :]
    spec = np.fft.rfft(windowed, n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2) / N_FFT
    mel_energies = np.maximum(power @ _MEL_FBANK.T, 1e-10)
    log_mel = np.log(mel_energies)
    mfcc = log_mel @ _DCT_MATRIX.T
    mfcc_mean = np.mean(mfcc, axis=0)

    # Estimate median F0 across voiced frames (strong cue for male vs female voices)
    f0_values: list[float] = []
    step = max(1, len(active_frames) // 60)
    for frame in active_frames[::step]:
        f0 = _estimate_frame_f0(frame)
        if f0 is not None:
            f0_values.append(f0)
    median_f0 = float(np.median(f0_values)) if len(f0_values) >= 3 else None

    # Normalize vocal-tract MFCCs (drop c1 channel tilt, keep c2..c16)
    vt = mfcc_mean[1:]
    vt_norm = float(np.linalg.norm(vt))
    if vt_norm <= 1e-8:
        return None
    return (vt / vt_norm).astype(np.float32), median_f0


def _combine_vt_and_f0(vt: np.ndarray, f0_hz: float | None) -> np.ndarray:
    """Combine 15-dim vocal-tract vector with scaled log-F0 and L2-normalize."""
    f0_feature = (np.log2(f0_hz / 155.0) * 1.0) if f0_hz is not None else 0.0
    combined = np.concatenate([vt, np.array([f0_feature], dtype=np.float32)])
    norm = float(np.linalg.norm(combined))
    return (combined / norm).astype(np.float32) if norm > 1e-8 else vt


def read_wav_pcm_16k(wav_bytes: bytes) -> bytes:
    """Read 16 kHz mono s16le PCM bytes from a WAV payload."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            raise ValueError(
                f"Expected 16 kHz mono 16-bit WAV, got "
                f"{wf.getframerate()} Hz, {wf.getnchannels()} ch, {wf.getsampwidth()*8}-bit"
            )
        return wf.readframes(wf.getnframes())


class VoiceProfileStore:
    """File-backed store of enrolled speaker voiceprints."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._cached_mtime: float | None = None
        self._profiles: dict[str, tuple[np.ndarray, float | None, int]] = {}

    def _ensure_loaded(self) -> None:
        if not self.path.exists():
            self._profiles = {}
            self._cached_mtime = None
            return
        mtime = self.path.stat().st_mtime
        if self._cached_mtime == mtime:
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        loaded: dict[str, tuple[np.ndarray, float | None, int]] = {}
        for name, entry in (raw.get("profiles") or {}).items():
            vec = np.asarray(entry["vector"], dtype=np.float32)
            # Support both 15-dim vt-only and legacy 16-dim [vt, f0] stored vectors
            vt = vec[: N_MFCC - 1]
            norm = float(np.linalg.norm(vt))
            if norm > 1e-8:
                loaded[name] = (
                    (vt / norm).astype(np.float32),
                    entry.get("median_f0"),
                    int(entry.get("sample_count", 1)),
                )
        self._profiles = loaded
        self._cached_mtime = mtime

    def list_profiles(self) -> list[str]:
        """Return enrolled speaker names."""
        self._ensure_loaded()
        return sorted(self._profiles)

    def enroll_pcm(self, name: str, pcm_16k: bytes, *, replace: bool = False) -> dict[str, Any]:
        """Enroll or update a speaker profile from 16 kHz mono s16le PCM."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Speaker name must not be empty")
        extracted = extract_voice_features(pcm_16k)
        if extracted is None:
            raise ValueError("Audio clip has insufficient active speech for enrollment")
        new_vec, new_f0 = extracted

        self._ensure_loaded()
        if not replace and clean_name in self._profiles:
            old_vec, old_f0, count = self._profiles[clean_name]
            combined = old_vec * count + new_vec
            combined /= float(np.linalg.norm(combined))
            if old_f0 is not None and new_f0 is not None:
                merged_f0: float | None = (old_f0 * count + new_f0) / (count + 1)
            else:
                merged_f0 = new_f0 if new_f0 is not None else old_f0
            self._profiles[clean_name] = (combined.astype(np.float32), merged_f0, count + 1)
        else:
            self._profiles[clean_name] = (new_vec, new_f0, 1)

        self._save()
        vec, median_f0, count = self._profiles[clean_name]
        return {"name": clean_name, "sample_count": count, "median_f0": median_f0, "dim": len(vec)}

    def remove_profile(self, name: str) -> bool:
        """Remove an enrolled speaker profile."""
        self._ensure_loaded()
        if name not in self._profiles:
            return False
        del self._profiles[name]
        self._save()
        return True

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "profiles": {
                name: {
                    "vector": [round(float(x), 6) for x in vec],
                    "median_f0": round(f0, 2) if f0 is not None else None,
                    "sample_count": count,
                }
                for name, (vec, f0, count) in self._profiles.items()
            },
        }
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self._cached_mtime = self.path.stat().st_mtime

    def identify(
        self,
        pcm_16k: bytes,
        *,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    ) -> SpeakerMatch | None:
        """Identify the closest enrolled speaker, or None if below threshold/margin."""
        self._ensure_loaded()
        if not self._profiles:
            return None
        extracted = extract_voice_features(pcm_16k)
        if extracted is None:
            return None
        vec, median_f0 = extracted

        scores: list[tuple[float, str]] = []
        for name, (profile_vt, profile_f0, _count) in self._profiles.items():
            if len(profile_vt) != len(vec):
                continue
            if median_f0 is not None and profile_f0 is not None:
                q = _combine_vt_and_f0(vec, median_f0)
                p = _combine_vt_and_f0(profile_vt, profile_f0)
                sim = float(np.dot(q, p))
            else:
                sim = float(np.dot(vec, profile_vt))
            scores.append((sim, name))
        if not scores:
            return None

        scores.sort(reverse=True)
        best_sim, best_name = scores[0]
        second_sim = scores[1][0] if len(scores) > 1 else 0.0
        margin = best_sim - second_sim

        if best_sim < similarity_threshold:
            return None
        if len(scores) > 1 and margin < margin_threshold:
            return None
        return SpeakerMatch(
            name=best_name,
            confidence=round(best_sim, 4),
            margin=round(margin, 4),
            median_f0_hz=round(median_f0, 1) if median_f0 is not None else None,
        )

    def score_pcm(self, pcm_16k: bytes) -> dict[str, Any]:
        """Return raw similarity scores and F0 for diagnostics."""
        self._ensure_loaded()
        extracted = extract_voice_features(pcm_16k)
        if extracted is None:
            return {"active": False, "median_f0_hz": None, "scores": {}}
        vec, median_f0 = extracted
        scores: dict[str, float] = {}
        for name, (profile_vt, profile_f0, _count) in self._profiles.items():
            if len(profile_vt) != len(vec):
                continue
            if median_f0 is not None and profile_f0 is not None:
                sim = float(
                    np.dot(
                        _combine_vt_and_f0(vec, median_f0),
                        _combine_vt_and_f0(profile_vt, profile_f0),
                    )
                )
            else:
                sim = float(np.dot(vec, profile_vt))
            scores[name] = round(sim, 4)
        return {
            "active": True,
            "median_f0_hz": round(median_f0, 1) if median_f0 is not None else None,
            "scores": dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True)),
        }
