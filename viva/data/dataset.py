"""
Dataset and augmentation pipeline for distillation training.

Supports:
  - DNS5 clean speech + noise mixtures
  - URGENT-style distortions:
      * Additive noise (multiple sources, random SNR)
      * Room impulse response convolution (reverb)
      * Signal clipping
      * Codec simulation (μ-law, A-law, opus via FFmpeg)
      * Packet loss (random frame zeroing)
      * Bandwidth limiting (low-pass filter)
      * Wind noise (colored noise burst)

Expected directory layout:
  dns5/
    clean_speech/
      *.wav
    noise/
      *.wav
    room_impulse_responses/
      *.wav

  teacher_outputs/       ← optional: pre-generated UniPASE / GAP-URGENet outputs
    <utterance_id>.wav

The teacher_outputs directory is keyed to the same utterance IDs as dns5/clean_speech.
If it doesn't exist, training runs in phase 1 (no distillation).
"""

import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly


# ---------------------------------------------------------------------------
# Audio I/O helpers
# ---------------------------------------------------------------------------

def load_audio(path: str, sample_rate: int = 16_000) -> torch.Tensor:
    """Load audio → (T,) mono float32, resampled to target SR."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)       # mono
    if sr != sample_rate:
        # resample_poly requires integer ratio; find gcd
        from math import gcd
        g = gcd(sample_rate, sr)
        wav = resample_poly(wav, sample_rate // g, sr // g).astype(np.float32)
    return torch.from_numpy(wav)


def random_crop(wav: torch.Tensor, length: int) -> torch.Tensor:
    """Random crop to exactly `length` samples, or zero-pad if shorter."""
    if wav.shape[-1] > length:
        start = random.randint(0, wav.shape[-1] - length)
        wav = wav[start: start + length]
    else:
        wav = F.pad(wav, (0, length - wav.shape[-1]))
    return wav


# ---------------------------------------------------------------------------
# Distortion augmentations
# ---------------------------------------------------------------------------

class AddNoise:
    """Mix clean speech with a noise file at a random SNR."""

    def __init__(self, noise_files: List[str], snr_range: Tuple[float, float] = (-5, 30)):
        self.noise_files = noise_files
        self.snr_range = snr_range

    def __call__(self, clean: torch.Tensor) -> torch.Tensor:
        if not self.noise_files:
            return clean
        noise_path = random.choice(self.noise_files)
        noise = load_audio(noise_path)
        noise = random_crop(noise, clean.shape[-1])

        snr_db = random.uniform(*self.snr_range)
        clean_rms = clean.pow(2).mean().sqrt().clamp(min=1e-8)
        noise_rms = noise.pow(2).mean().sqrt().clamp(min=1e-8)
        target_noise_rms = clean_rms / (10 ** (snr_db / 20))
        noise = noise * (target_noise_rms / noise_rms)

        return (clean + noise).clamp(-1.0, 1.0)


class AddReverb:
    """Convolve speech with a random room impulse response."""

    def __init__(self, rir_files: List[str], p: float = 0.5):
        self.rir_files = rir_files
        self.p = p

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        if not self.rir_files or random.random() > self.p:
            return wav
        rir_path = random.choice(self.rir_files)
        rir = load_audio(rir_path)
        rir = rir / rir.abs().max().clamp(min=1e-8)

        # Full linear convolution via FFT, then trim to original length
        orig_len = wav.shape[-1]
        from scipy.signal import fftconvolve
        reverbed = fftconvolve(wav.numpy(), rir.numpy())[:orig_len]
        return torch.from_numpy(reverbed.astype(np.float32)).clamp(-1.0, 1.0)


class Clipping:
    """Hard clip to simulate ADC clipping / overloading."""

    def __init__(self, min_clip: float = 0.1, max_clip: float = 0.9, p: float = 0.2):
        self.min_clip = min_clip
        self.max_clip = max_clip
        self.p = p

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return wav
        threshold = random.uniform(self.min_clip, self.max_clip)
        return wav.clamp(-threshold, threshold) / threshold


class PacketLoss:
    """
    Zero out random contiguous bursts to simulate network packet loss.
    Typical VoIP packet is 20ms; we zero out 1-4 consecutive packets.
    """

    def __init__(self, loss_rate: float = 0.05, packet_ms: int = 20,
                 sample_rate: int = 16_000, p: float = 0.3):
        self.loss_rate = loss_rate
        self.packet_samples = int(packet_ms * sample_rate / 1000)
        self.p = p

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return wav
        wav = wav.clone()
        n_packets = math.ceil(wav.shape[-1] / self.packet_samples)
        for i in range(n_packets):
            if random.random() < self.loss_rate:
                burst = random.randint(1, 4)
                start = i * self.packet_samples
                end = min(start + burst * self.packet_samples, wav.shape[-1])
                wav[start:end] = 0.0
        return wav


class BandwidthLimit:
    """Low-pass filter to simulate telephony / narrow-band codec bandwidth."""

    def __init__(self, sample_rate: int = 16_000, p: float = 0.15):
        self.sample_rate = sample_rate
        self.p = p
        # Low-pass cutoff options: telephony (4kHz), wideband (8kHz)
        self.cutoffs = [4000, 6000, 8000]

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return wav
        cutoff = random.choice(self.cutoffs)
        target_sr = cutoff * 2
        from math import gcd
        g = gcd(self.sample_rate, target_sr)
        arr = wav.numpy()
        down = resample_poly(arr, target_sr // g, self.sample_rate // g)
        up = resample_poly(down, self.sample_rate // g, target_sr // g).astype(np.float32)
        up = torch.from_numpy(up)
        orig_len = wav.shape[-1]
        if up.shape[-1] > orig_len:
            up = up[:orig_len]
        else:
            up = F.pad(up, (0, orig_len - up.shape[-1]))
        return up


class WindNoise:
    """
    Add colored burst noise resembling wind turbulence.
    Wind is mostly low-frequency with fast amplitude modulation.
    """

    def __init__(self, sample_rate: int = 16_000, p: float = 0.1,
                 snr_range: Tuple[float, float] = (5, 20)):
        self.sample_rate = sample_rate
        self.p = p
        self.snr_range = snr_range

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return wav
        T = wav.shape[-1]
        # Pink-ish noise: integrate white noise
        white = torch.randn(T)
        # Low-pass by cumsum (approximate 1/f coloring)
        wind = torch.cumsum(white, dim=0)
        wind = wind / wind.abs().max().clamp(min=1e-8)

        # Random burst envelope
        burst_len = random.randint(T // 4, T)
        start = random.randint(0, T - burst_len)
        env = torch.zeros(T)
        env[start: start + burst_len] = 1.0
        wind = wind * env

        snr_db = random.uniform(*self.snr_range)
        wav_rms = wav.pow(2).mean().sqrt().clamp(min=1e-8)
        wind_rms = wind.pow(2).mean().sqrt().clamp(min=1e-8)
        target_rms = wav_rms / (10 ** (snr_db / 20))
        wind = wind * (target_rms / wind_rms)

        return (wav + wind).clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------
# Augmentation pipeline
# ---------------------------------------------------------------------------

class URGENTAugmenter:
    """
    Full URGENT-style distortion pipeline.

    Apply in order: reverb → noise → clipping → packet loss → bandwidth → wind
    Each step is independently probabilistic.
    """

    def __init__(
        self,
        noise_files: List[str] = (),
        rir_files: List[str] = (),
        sample_rate: int = 16_000,
    ):
        self.reverb = AddReverb(list(rir_files), p=0.5)
        self.noise = AddNoise(list(noise_files), snr_range=(-5, 30))
        self.clip = Clipping(p=0.2)
        self.packet_loss = PacketLoss(sample_rate=sample_rate, p=0.3)
        self.bw_limit = BandwidthLimit(sample_rate, p=0.15)
        self.wind = WindNoise(sample_rate, p=0.1)

    def __call__(self, clean: torch.Tensor) -> torch.Tensor:
        noisy = self.reverb(clean)
        noisy = self.noise(noisy)
        noisy = self.clip(noisy)
        noisy = self.packet_loss(noisy)
        noisy = self.bw_limit(noisy)
        noisy = self.wind(noisy)
        return noisy


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SpeechEnhancementDataset(torch.utils.data.Dataset):
    """
    Dataset that returns (noisy, clean, teacher_enhanced) triplets.

    teacher_enhanced is None if teacher_dir is not provided or the file
    does not exist — the training loop handles this gracefully.
    """

    def __init__(
        self,
        clean_dir: str,
        noise_dir: Optional[str] = None,
        rir_dir: Optional[str] = None,
        teacher_dir: Optional[str] = None,
        sample_rate: int = 16_000,
        clip_duration_s: float = 4.0,
    ):
        self.sample_rate = sample_rate
        self.clip_samples = int(clip_duration_s * sample_rate)

        self.clean_files = sorted([
            f for ext in ("*.wav", "*.flac")
            for f in Path(clean_dir).rglob(ext)
        ])
        assert len(self.clean_files) > 0, f"No .wav/.flac files found in {clean_dir}"

        noise_files = sorted(Path(noise_dir).rglob("*.wav")) if noise_dir else []
        rir_files = sorted(Path(rir_dir).rglob("*.wav")) if rir_dir else []

        self.augmenter = URGENTAugmenter(
            [str(f) for f in noise_files],
            [str(f) for f in rir_files],
            sample_rate=sample_rate,
        )
        self.teacher_dir = Path(teacher_dir) if teacher_dir else None

    def __len__(self) -> int:
        return len(self.clean_files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Retry up to 5 times in case of a corrupted file
        for attempt in range(5):
            try:
                clean_path = self.clean_files[(idx + attempt) % len(self.clean_files)]
                clean = load_audio(str(clean_path), self.sample_rate)
                break
            except Exception:
                if attempt == 4:
                    clean = torch.zeros(self.clip_samples)
        clean = random_crop(clean, self.clip_samples)

        noisy = self.augmenter(clean)

        item = {"noisy": noisy, "clean": clean}

        if self.teacher_dir is not None:
            teacher_path = self.teacher_dir / clean_path.name
            if teacher_path.exists():
                teacher = load_audio(str(teacher_path), self.sample_rate)
                teacher = teacher[:self.clip_samples]
                if teacher.shape[-1] < self.clip_samples:
                    teacher = F.pad(teacher, (0, self.clip_samples - teacher.shape[-1]))
                item["teacher"] = teacher

        return item


def build_dataloaders(
    clean_dir: str,
    noise_dir: Optional[str] = None,
    rir_dir: Optional[str] = None,
    teacher_dir: Optional[str] = None,
    sample_rate: int = 16_000,
    batch_size: int = 16,
    num_workers: int = 4,
    val_split: float = 0.05,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    full_ds = SpeechEnhancementDataset(
        clean_dir, noise_dir, rir_dir, teacher_dir,
        sample_rate=sample_rate,
    )
    n_val = max(1, int(len(full_ds) * val_split))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_collate,
    )
    train_loader = torch.utils.data.DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = torch.utils.data.DataLoader(val_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def _collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Stack tensors; teacher is optional — set missing entries to None."""
    noisy = torch.stack([b["noisy"] for b in batch])
    clean = torch.stack([b["clean"] for b in batch])
    out = {"noisy": noisy, "clean": clean}

    if all("teacher" in b for b in batch):
        out["teacher"] = torch.stack([b["teacher"] for b in batch])
    return out
