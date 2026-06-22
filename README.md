# VoxFuse — Open-Source Krisp VIVA Competitor

Real-time streaming speech enhancement using knowledge distillation from URGENT 2026 teacher models.

## What is this?

Most top speech enhancement systems (UniPASE, GAP-URGENet) optimize for benchmark quality, not real-time latency. This project bridges that gap:

- **Teacher**: URGENT 2026 winners (UniPASE / GAP-URGENet) — offline, high quality
- **Student**: Streaming Conformer + CRN + Deep Filter — real-time, CPU-deployable

The student learns to match the teacher's output quality at a fraction of the compute.

## Targets

| Metric | Target |
|--------|--------|
| Latency | <20ms per chunk |
| RTF (CPU) | <0.6x |
| Parameters | <12M |
| Deployment | ONNX / WebRTC |

## Architecture

```
Noisy audio (20ms chunks)
    ↓
STFT → [real, imag]
    ↓
CRN Encoder (causal 2D conv)
    ↓
Streaming Conformer (Flash Attention, causal)
    ↓
CRN Decoder + Deep Filter Head
    ↓
iSTFT → Enhanced audio
```

- **Causal-only**: no future frame leakage, suitable for live calls
- **Flash Attention 2**: via `F.scaled_dot_product_attention(is_causal=True)` on Ampere+ GPUs
- **Deep Filtering**: complex filter taps per subband — more expressive than a magnitude mask
- **StreamingState**: chunk-by-chunk wrapper with lookahead buffer for real-time use

## Training Strategy

```
Phase 1 ✅  MR-STFT + SI-SNR against clean reference
Phase 2 🔜  + Distillation loss matching GAP-URGENet teacher output
Phase 3 🔜  + WavLM feature loss for semantic alignment
```

## Phase 1 Results

5 epochs, NVIDIA L4, LibriSpeech + OpenSLR noise/RIRs, ~56s/epoch.

| Epoch | Val Loss |
|-------|----------|
| 0 | 18.41 |
| 1 | 14.69 |
| 2 | 12.96 |
| 3 | 11.92 |
| 4 | **10.60** |

## Quickstart

```bash
pip install -r viva/requirements.txt

# Train (Phase 1 — no teacher needed)
cd viva
python train.py --config config.yaml

# Streaming inference on a file
python infer_stream.py --checkpoint checkpoints/best.pt \
                       --input noisy.wav --output enhanced.wav

# Export to ONNX
python scripts/export_onnx.py --checkpoint checkpoints/best.pt --output model.onnx
```

## Project Structure

```
viva/
├── models/student.py          # Student model
├── losses/losses.py           # MR-STFT, SI-SNR, distillation, WavLM losses
├── data/dataset.py            # Data loader + URGENT augmentations
├── scripts/
│   ├── generate_teacher_outputs.py   # Run teacher offline
│   └── export_onnx.py               # ONNX export + INT8 quantisation
├── train.py                   # Training loop
├── infer_stream.py            # Streaming inference
├── config.yaml                # Hyperparameters
└── SPEC.md                    # Full architecture spec and roadmap
```

## Roadmap

- [x] Phase 1: baseline denoising (MR-STFT + SI-SNR)
- [ ] Phase 2: build GAP-URGENet teacher (WavLM + HiFi-GAN + fusion), distillation training
- [ ] Phase 3: WavLM feature loss for phonetic alignment
- [ ] UniPASE teacher (WavLM-Large + HiFi-GAN + PostNet)
- [ ] DNS5 full dataset training
- [ ] ONNX export + WebRTC integration

## References

- [URGENT 2026 Challenge](https://urgent-challenge.github.io/urgent2026)
- [DeepFilterNet 3](https://github.com/Rikorose/DeepFilterNet)
- [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm)
- [HiFi-GAN](https://github.com/jik876/hifi-gan)
