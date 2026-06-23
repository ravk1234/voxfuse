# VIVA — Open-Source Krisp VIVA Competitor

A real-time streaming speech enhancement system targeting Krisp VIVA quality at DeepFilterNet latency. Built using knowledge distillation from URGENT 2026 teacher models.

---

## Status

### Done ✅
- [x] Student model — CRN encoder + causal Conformer (Flash Attention) + Deep Filter head (11.2M params)
- [x] Streaming inference — `StreamingState` wrapper, 20ms chunks, configurable lookahead
- [x] Loss functions — MR-STFT, SI-SNR, distillation stub, WavLM stub
- [x] URGENT-style augmentation pipeline — noise, reverb, clipping, packet loss, bandwidth limit, wind noise
- [x] Training loop — AdamW + warmup-cosine LR, AMP, TF32, Flash Attention on L4
- [x] ONNX export script with INT8 quantisation
- [x] **Phase 1 training** — 5 epochs, LibriSpeech + OpenSLR noise/RIRs, val loss 18.41 → 10.60
- [x] `checkpoints/best.pt` saved (epoch 4)
- [x] SPEC.md + README pushed to GitHub (`ravk1234/voxfuse`)

### In Progress 🔄
- [ ] Phase 2 — Build GAP-URGENet teacher
  - [ ] Generative branch: WavLM-Base encoder + adapter
  - [ ] HiFi-GAN vocoder (load pre-trained, fine-tune)
  - [ ] Fusion module (learned per-frame soft weighting)
  - [ ] Bandwidth extension post-filter

### Up Next 🔜
- [ ] Phase 2 — Generate teacher outputs for all 6,889 LibriSpeech files (~20 min on L4)
- [ ] Phase 2 — Resume student training from `best.pt` with distillation loss (50 epochs, ~1h)
- [ ] Phase 3 — WavLM feature loss for phonetic/semantic alignment
- [ ] UniPASE teacher — WavLM-Large + HiFi-GAN + PostNet (higher quality ceiling)
- [ ] DNS5 full dataset — 500h+ clean speech, 180h noise (major quality jump)
- [ ] ONNX export + RTF validation on CPU after Phase 2
- [ ] WebRTC integration — ONNX Runtime C++ plugin, 20ms chunk I/O

---

## Goal

Build an open-source alternative to Krisp VIVA that achieves:

| Target | Value |
|--------|-------|
| Latency | <20ms per chunk |
| RTF on CPU | <0.6x (real-time capable) |
| Quality | URGENT 2026 level (DNSMOS >3.5) |
| Deployment | ONNX / WebRTC compatible |
| Parameters | <12M |

---

## Architecture: Student Model

```
Noisy audio (20ms chunks)
    ↓
STFT (fft=512, hop=10ms)
    ↓
[real, imag] → (B, 2, 257, T)
    ↓
CRN Encoder (causal 2D conv, 4 layers, stride-2 freq downsampling)
    ↓
Flatten freq → Streaming Conformer (6 layers, dim=256, Flash Attention)
    ↓
CRN Decoder (transposed conv + skip connections)
    ↓
Deep Filter Head (complex filter taps per subband + magnitude mask)
    ↓
iSTFT → Enhanced audio
```

### Key design decisions

- **Causal-only**: all convolutions left-padded, attention uses `is_causal=True` (Flash Attention 2 on GPU)
- **Deep Filter**: predicts `order=5` complex taps per frequency bin — more expressive than a simple mask, captures cross-frequency interaction
- **GRU fallback**: `use_gru=True` swaps the Conformer for a stacked GRU for CPU-only environments (not needed on GPU)
- **Chunk streaming**: `StreamingState` wraps the model for 20ms chunk-by-chunk inference with configurable lookahead

### Model variants

| Variant | Params | CPU RTF | ms/chunk |
|---------|--------|---------|----------|
| XS | 1.8M | 0.36x | 7ms |
| S | 2.5M | 0.56x | 11ms |
| **M (default)** | **11.2M** | **<1.0x** | **~15ms** |

---

## Training Strategy: 3-Phase Distillation

The URGENT 2026 winners (UniPASE, GAP-URGENet) teach us **what ideal enhanced speech looks like**, even though they are too slow to deploy. We use them as offline teachers.

```
Phase 1: MR-STFT + SI-SNR against clean reference
            ↓  (establishes baseline denoising)
Phase 2: + Distillation loss matching teacher enhanced output
            ↓  (lifts quality toward URGENT level)
Phase 3: + WavLM feature loss for semantic alignment
            ↓  (ensures phonetic correctness)
```

### Why this works

- **Current open-source denoisers** learn acoustics (spectral masks)
- **URGENT 2026 winners** learn speech (WavLM representations → vocoder reconstruction)
- **Our student** learns to approximate teacher output with a real-time causal architecture
- This is how most high-performance production speech systems are built: large offline teacher → tiny streaming student

---

## Phase 1 — Completed ✅

### Data
- **Clean speech**: LibriSpeech dev-clean + test-clean (6,889 utterances, ~10h)
- **Noise**: OpenSLR RIRS_NOISES pointsource_noises (843 files)
- **RIRs**: OpenSLR real_rirs_isotropic_noises (417 files)

### URGENT-style augmentations (applied on-the-fly)
1. Room impulse response convolution (p=0.5)
2. Additive noise (SNR: −5 to +30 dB)
3. Hard clipping (p=0.2, threshold 0.1–0.9)
4. Packet loss (20ms bursts, 5% loss rate, p=0.3)
5. Bandwidth limiting (downsample to 4/6/8kHz, p=0.15)
6. Wind noise (pink burst noise, p=0.1)

### Training config
```yaml
sample_rate: 16000
clip_duration_s: 4.0
batch_size: 32
crn_channels: [16, 32, 64, 128]
conformer_dim: 256
conformer_layers: 6
lr: 3e-4  # warmup 2000 steps → cosine decay
```

### Results (5 epochs, L4 GPU, ~56s/epoch)

| Epoch | Val MR-STFT | Val SI-SNR | Val Total |
|-------|-------------|------------|-----------|
| 0 | 4.29 | 28.24 | 18.41 |
| 1 | 3.69 | 22.01 | 14.69 |
| 2 | 3.58 | 18.76 | 12.96 |
| 3 | 3.55 | 16.73 | 11.92 |
| 4 | 3.44 | 14.31 | **10.60** ← best.pt |

Checkpoint: `checkpoints/best.pt`

---

## Phase 2 — Planned: GAP-URGENet Teacher

### Why GAP-URGENet over UniPASE

UniPASE regenerates all speech through a neural vocoder (slow, speaker-identity drift).
GAP-URGENet uses a **fusion** of predictive + generative branches — our student's architecture mirrors the predictive branch exactly.

### GAP-URGENet architecture to build

```
Noisy audio
    ├── Predictive branch  ←  our Phase 1 student (already trained)
    │       CRN + Conformer → Enhanced spectrogram
    │
    ├── Generative branch  ←  TO BUILD
    │       WavLM-Base encoder
    │       → Adapter (2-layer MLP on WavLM features)
    │       → HiFi-GAN vocoder (pre-trained, fine-tuned)
    │
    └── Fusion module  ←  TO BUILD
            Learned soft weighting: α·predictive + (1−α)·generative
            Per-frame, per-frequency α predicted from both branches
    ↓
Bandwidth extension (upsample + learned post-filter)
    ↓
Enhanced audio (teacher output, offline)
```

### Plan

1. **Load pre-trained HiFi-GAN** (universalvoice or LibriTTS checkpoint) — avoids training vocoder from scratch (~2 weeks → ~0)
2. **Build adapter** — 2 linear layers projecting WavLM features to mel space
3. **Fine-tune**: freeze WavLM, freeze most of HiFi-GAN, train only adapter + fusion + post-filter
4. **Generate teacher outputs** for all 6,889 LibriSpeech files
5. **Resume Phase 2 training** from `checkpoints/best.pt` with distillation loss

### Time estimate

| Step | Estimated time |
|------|----------------|
| Code generative branch + fusion | 4–6 hours |
| Download WavLM-Base + HiFi-GAN | 10 min |
| Fine-tune on L4 | 4–6 hours |
| Generate teacher outputs (6,889 files) | ~20 min |
| Phase 2 student distillation (50 epochs) | ~1 hour |
| **Total** | **~1 day** |

---

## Phase 3 — Planned: WavLM Feature Loss

Adds a semantic alignment loss: student output must match WavLM hidden states of the clean reference. Pushes the student toward phonetically correct speech rather than just spectrally similar.

Requires ~2GB extra VRAM. Enable with `use_wavlm: true` in config.

---

## UniPASE — Future Work

Full UniPASE architecture (WavLM-Large → Adapter → HiFi-GAN → PostNet) can be built after GAP-URGENet is stable. It achieves higher objective scores but has worse speaker identity preservation. Building it requires:

- WavLM-Large (~1.3GB)
- HiFi-GAN fine-tuned on URGENT-distorted speech
- PostNet (5-layer CNN bandwidth extension)

Would be used as a **second teacher** alongside GAP-URGENet for ensemble distillation.

---

## Deployment

```bash
# Export to ONNX after training
python scripts/export_onnx.py --checkpoint checkpoints/best.pt --output model.onnx

# Optional INT8 quantisation (~2x speedup, minimal quality loss)
python scripts/export_onnx.py --checkpoint checkpoints/best.pt --output model.onnx --quantize

# Streaming inference on a file
python infer_stream.py --checkpoint checkpoints/best.pt --input noisy.wav --output enhanced.wav
```

### WebRTC integration path
- ONNX Runtime C++ SDK → native plugin
- 20ms chunk input → 20ms enhanced output
- 20ms lookahead buffer maintained in `StreamingState`

---

## Project Structure

```
viva/
├── models/
│   └── student.py          # CRN + Conformer + DeepFilter student
├── losses/
│   └── losses.py           # MR-STFT, SI-SNR, Distillation, WavLM losses
├── data/
│   └── dataset.py          # LibriSpeech/DNS5 loader + URGENT augmentations
├── scripts/
│   ├── generate_teacher_outputs.py   # Run teacher offline, save .wav targets
│   └── export_onnx.py               # ONNX export + INT8 quantisation
├── train.py                # 3-phase training loop
├── infer_stream.py         # Chunk-by-chunk streaming inference
├── config.yaml             # All hyperparameters
└── SPEC.md                 # This file
```

---

## Data To Add (Next)

For serious quality improvement beyond LibriSpeech:

| Dataset | Size | Purpose |
|---------|------|---------|
| DNS5 clean speech | ~500h | Better speaker diversity |
| DNS5 noise | ~180h | Real-world noise types |
| VCTK | ~44h | Multiple accents |
| OpenSLR simulated RIRs | ~10k rooms | More reverb variety |
| URGENT 2026 distortions | — | Codec artifacts, packet loss, clipping |

---

## References

- URGENT 2026 Challenge: https://urgent-challenge.github.io/urgent2026
- DeepFilterNet 3: https://github.com/Rikorose/DeepFilterNet
- WavLM: https://github.com/microsoft/unilm/tree/master/wavlm
- HiFi-GAN: https://github.com/jik876/hifi-gan
- OpenSLR RIRs: https://www.openslr.org/28/
- LibriSpeech: https://www.openslr.org/12/
