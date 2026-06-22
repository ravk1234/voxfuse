"""
Streaming inference demo — process a file chunk-by-chunk exactly as a live call would.

Usage:
    python infer_stream.py --checkpoint checkpoints/best.pt --input noisy.wav --output enhanced.wav
    python infer_stream.py --checkpoint checkpoints/best.pt --input noisy.wav --output enhanced.wav \\
                           --chunk_ms 20 --lookahead_ms 20
"""

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from math import gcd

from models.student import StreamingEnhancer, StreamingState


def run(
    checkpoint_path: str,
    input_path: str,
    output_path: str,
    chunk_ms: int = 20,
    lookahead_ms: int = 20,
    device: str = "cpu",
):
    dev = torch.device(device)

    # Load model
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    sample_rate = cfg.get("sample_rate", 16_000)

    model = StreamingEnhancer(
        sample_rate=sample_rate,
        fft_size=cfg.get("fft_size", 512),
        hop_size=cfg.get("hop_size", 160),
        win_size=cfg.get("win_size", 512),
        crn_channels=cfg.get("crn_channels", [16, 32, 64, 128]),
        conformer_dim=cfg.get("conformer_dim", 256),
        conformer_heads=cfg.get("conformer_heads", 4),
        conformer_layers=cfg.get("conformer_layers", 4),
        deep_filter_order=cfg.get("deep_filter_order", 5),
    )
    model.load_state_dict(ckpt["model"])

    chunk_samples = int(chunk_ms * sample_rate / 1000)
    lookahead_samples = int(lookahead_ms * sample_rate / 1000)

    streamer = StreamingState(model, chunk_samples, lookahead_samples, dev)

    # Load audio
    wav_np, sr = sf.read(input_path, dtype="float32", always_2d=True)
    wav_np = wav_np.mean(axis=1)
    if sr != sample_rate:
        g = gcd(sample_rate, sr)
        wav_np = resample_poly(wav_np, sample_rate // g, sr // g).astype(np.float32)
    wav = torch.from_numpy(wav_np)

    # Process chunk-by-chunk
    output_chunks = []
    n_chunks = (wav.shape[-1] + chunk_samples - 1) // chunk_samples

    t0 = time.perf_counter()
    for i in range(n_chunks):
        chunk = wav[i * chunk_samples: (i + 1) * chunk_samples]
        if chunk.shape[-1] < chunk_samples:
            chunk = torch.nn.functional.pad(chunk, (0, chunk_samples - chunk.shape[-1]))
        out = streamer.process(chunk)
        output_chunks.append(out)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    audio_ms = wav.shape[-1] / sample_rate * 1000
    rtf = elapsed_ms / audio_ms
    print(f"Audio: {audio_ms:.0f} ms  |  Processing: {elapsed_ms:.1f} ms  |  RTF: {rtf:.3f}x")
    print(f"Avg per chunk ({chunk_ms}ms): {elapsed_ms / n_chunks:.2f} ms")

    # Save output
    enhanced = torch.cat(output_chunks)[: wav.shape[-1]]
    sf.write(output_path, enhanced.numpy(), sample_rate)
    print(f"Saved → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="enhanced.wav")
    parser.add_argument("--chunk_ms", type=int, default=20)
    parser.add_argument("--lookahead_ms", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args.checkpoint, args.input, args.output, args.chunk_ms, args.lookahead_ms, args.device)
