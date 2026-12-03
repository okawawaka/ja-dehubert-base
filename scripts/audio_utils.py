"""Shared audio loading, resampling, and SNR noise mixing utilities."""

from __future__ import annotations

import numpy as np
import soundfile as sf
import soxr


def load_audio_16k(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load audio as mono float32 array resampled to target_sr."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        audio = soxr.resample(audio, sr, target_sr).astype(np.float32)
    return audio


def crop_or_pad_noise(noise: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Crop or tile noise array to match target_len."""
    if len(noise) == 0:
        return np.zeros(target_len, dtype=np.float32)
    if len(noise) < target_len:
        repeats = (target_len // len(noise)) + 1
        noise = np.tile(noise, repeats)
    max_start = len(noise) - target_len
    start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    return noise[start : start + target_len]


def mix_noise_at_snr(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mix noise into clean speech at the specified SNR (dB)."""
    noise_seg = crop_or_pad_noise(noise, len(clean), rng)
    clean_rms = float(np.sqrt(np.mean(clean ** 2) + 1e-12))
    noise_rms = float(np.sqrt(np.mean(noise_seg ** 2) + 1e-12))
    target_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise_seg * (target_noise_rms / noise_rms)
    mixed = clean + scaled_noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def normalize_waveform(wav: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance normalization matching Wav2Vec2/HuBERT feature extractor."""
    mean = float(np.mean(wav))
    std = float(np.sqrt(np.var(wav) + 1e-7))
    return ((wav - mean) / std).astype(np.float32)
