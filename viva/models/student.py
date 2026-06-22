"""
Streaming speech enhancement student model.

Architecture: CRN encoder → Streaming Conformer → Deep Filter head → iSTFT
- All operations are causal (or bounded lookahead)
- 20ms chunk size, optional 20-40ms lookahead
- Target: <5M parameters, CPU-deployable
- Designed for knowledge distillation from UniPASE / GAP-URGENet teachers
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# STFT helpers
# ---------------------------------------------------------------------------

class STFT(nn.Module):
    def __init__(self, fft_size: int = 512, hop_size: int = 160, win_size: int = 512):
        super().__init__()
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.win_size = win_size
        window = torch.hann_window(win_size)
        self.register_buffer("window", window)

    def transform(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T) → mag: (B, F, N), phase: (B, F, N)  where F = fft/2+1"""
        B = x.shape[0]
        spec = torch.stft(
            x.reshape(-1, x.shape[-1]),
            n_fft=self.fft_size,
            hop_length=self.hop_size,
            win_length=self.win_size,
            window=self.window,
            return_complex=True,
        )
        spec = spec.reshape(B, *spec.shape[-2:])   # (B, F, N)
        return spec.abs(), spec.angle()

    def complex_transform(self, x: torch.Tensor) -> torch.Tensor:
        """→ (B, 2, F, N) real/imag stacked"""
        B = x.shape[0]
        spec = torch.stft(
            x.reshape(-1, x.shape[-1]),
            n_fft=self.fft_size,
            hop_length=self.hop_size,
            win_length=self.win_size,
            window=self.window,
            return_complex=True,
        )
        spec = spec.reshape(B, *spec.shape[-2:])
        return torch.stack([spec.real, spec.imag], dim=1)   # (B, 2, F, N)

    def inverse(self, mag: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """mag/phase: (B, F, N) → (B, T)"""
        B = mag.shape[0]
        spec = torch.polar(mag, phase)
        wav = torch.istft(
            spec.reshape(-1, *spec.shape[-2:]),
            n_fft=self.fft_size,
            hop_length=self.hop_size,
            win_length=self.win_size,
            window=self.window,
        )
        return wav.reshape(B, -1)

    def inverse_complex(self, cspec: torch.Tensor) -> torch.Tensor:
        """cspec: (B, 2, F, N) → (B, T)"""
        spec = torch.complex(cspec[:, 0], cspec[:, 1])
        B = spec.shape[0]
        wav = torch.istft(
            spec.reshape(-1, *spec.shape[-2:]),
            n_fft=self.fft_size,
            hop_length=self.hop_size,
            win_length=self.win_size,
            window=self.window,
        )
        return wav.reshape(B, -1)


# ---------------------------------------------------------------------------
# Causal 2-D convolutions
# ---------------------------------------------------------------------------

class CausalConv2d(nn.Module):
    """2D conv causal in the time axis (pad left only)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Tuple[int, int] = (2, 3),
        stride: Tuple[int, int] = (1, 2),
        freq_padding: int = 1,
    ):
        super().__init__()
        kt, kf = kernel_size
        self.time_pad = kt - 1
        self.conv = nn.Conv2d(
            in_ch, out_ch, (kt, kf), stride=stride, padding=(0, freq_padding)
        )
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.PReLU(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, F)
        x = F.pad(x, (0, 0, self.time_pad, 0))
        return self.act(self.norm(self.conv(x)))


class CausalConvTranspose2d(nn.Module):
    """Transposed 2D conv causal in time axis for the decoder."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Tuple[int, int] = (2, 3),
        stride: Tuple[int, int] = (1, 2),
        freq_padding: int = 0,
        freq_out_padding: int = 1,
        last: bool = False,
    ):
        super().__init__()
        kt, kf = kernel_size
        self.time_pad = kt - 1
        self.conv_t = nn.ConvTranspose2d(
            in_ch, out_ch, (kt, kf), stride=stride,
            padding=(0, freq_padding), output_padding=(0, freq_out_padding),
        )
        self.norm = nn.Identity() if last else nn.BatchNorm2d(out_ch)
        self.act = nn.Identity() if last else nn.PReLU(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, 0, self.time_pad, 0))
        out = self.conv_t(x)
        # Remove the extra time frames produced by left-padding
        if self.time_pad > 0:
            out = out[:, :, self.time_pad:, :]
        return self.act(self.norm(out))


# ---------------------------------------------------------------------------
# CRN encoder / decoder
# ---------------------------------------------------------------------------

class CRNEncoder(nn.Module):
    """Convolutional encoder: compress frequency axis, build rich features."""

    def __init__(self, in_ch: int = 2, channels: List[int] = (16, 32, 64, 128)):
        super().__init__()
        ch_list = [in_ch] + list(channels)
        self.layers = nn.ModuleList(
            CausalConv2d(ch_list[i], ch_list[i + 1], kernel_size=(2, 3), stride=(1, 2))
            for i in range(len(channels))
        )
        self.out_channels = channels[-1]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        skips = []
        for layer in self.layers:
            x = layer(x)
            skips.append(x)
        return x, skips


class CRNDecoder(nn.Module):
    """Mirrored decoder with skip connections."""

    def __init__(self, channels: List[int] = (128, 64, 32, 16), out_ch: int = 2):
        super().__init__()
        ch_list = list(channels) + [out_ch]
        self.layers = nn.ModuleList()
        for i in range(len(channels)):
            is_last = i == len(channels) - 1
            self.layers.append(
                CausalConvTranspose2d(
                    ch_list[i] * 2,   # concat skip
                    ch_list[i + 1],
                    kernel_size=(2, 3),
                    stride=(1, 2),
                    freq_padding=0,
                    freq_out_padding=1,
                    last=is_last,
                )
            )

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        for layer, skip in zip(self.layers, reversed(skips)):
            # Align time/freq if needed (can differ by 1 due to odd sizes)
            if x.shape != skip.shape:
                x = x[:, :, : skip.shape[2], : skip.shape[3]]
            x = torch.cat([x, skip], dim=1)
            x = layer(x)
        return x


# ---------------------------------------------------------------------------
# Causal Conformer
# ---------------------------------------------------------------------------

class CausalDepthwiseConv1d(nn.Module):
    """Left-padded depthwise conv — causal in time."""

    def __init__(self, channels: int, kernel_size: int = 31):
        super().__init__()
        self.pad = kernel_size - 1
        self.dw_conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, padding=0)
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        x = x.transpose(1, 2)              # (B, C, T)
        x = F.pad(x, (self.pad, 0))
        x = self.bn(self.dw_conv(x))
        return x.transpose(1, 2)           # (B, T, C)


class CausalConformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, ff_mult: int = 4,
                 conv_kernel: int = 31, dropout: float = 0.1):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        # Feed-forward 1
        self.ff1_norm = nn.LayerNorm(dim)
        self.ff1 = nn.Sequential(
            nn.Linear(dim, dim * ff_mult), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(dim * ff_mult, dim), nn.Dropout(dropout),
        )
        # Causal attention — uses F.scaled_dot_product_attention with is_causal=True,
        # which dispatches to Flash Attention 2 on Ampere+ GPUs (compute ≥ 8.0)
        self.attn_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.attn_drop = dropout
        # Conv module
        self.conv_norm = nn.LayerNorm(dim)
        self.conv_pointwise_in = nn.Linear(dim, dim * 2)
        self.conv_dw = CausalDepthwiseConv1d(dim, conv_kernel)
        self.conv_pointwise_out = nn.Linear(dim, dim)
        self.conv_drop = nn.Dropout(dropout)
        # Feed-forward 2
        self.ff2_norm = nn.LayerNorm(dim)
        self.ff2 = nn.Sequential(
            nn.Linear(dim, dim * ff_mult), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(dim * ff_mult, dim), nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x = x + 0.5 * self.ff1(self.ff1_norm(x))

        # Flash-Attention causal MHSA
        a = self.attn_norm(x)
        qkv = self.qkv(a).reshape(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # each (B, heads, T, head_dim)
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=True,        # Flash Attention path on L4 / A100 / H100
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, T, C)
        x = x + self.attn_out(attn_out)

        c = self.conv_norm(x)
        c = self.conv_pointwise_in(c)       # (B, T, 2*dim)
        c = F.glu(c, dim=-1)               # (B, T, dim)
        c = self.conv_dw(c)
        c = F.silu(c)
        c = self.conv_drop(self.conv_pointwise_out(c))
        x = x + c

        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.out_norm(x)


# ---------------------------------------------------------------------------
# Deep Filter head (DeepFilterNet-style)
# ---------------------------------------------------------------------------

class DeepFilterHead(nn.Module):
    """
    Predict per-subband complex filter taps instead of a simple magnitude mask.
    This allows cross-frequency interaction and more expressive enhancement.

    For each frame, predicts `order` complex taps per frequency bin.
    Output is the filtered complex spectrum.
    """

    def __init__(self, hidden_dim: int, n_freqs: int, order: int = 5):
        super().__init__()
        self.order = order
        self.n_freqs = n_freqs
        # Predict real + imag taps for each frequency
        self.tap_proj = nn.Linear(hidden_dim, n_freqs * order * 2)
        # Magnitude mask as a refinement gate (keeps signal stable)
        self.mask_proj = nn.Linear(hidden_dim, n_freqs * 2)  # real + imag mask

    def forward(
        self,
        feat: torch.Tensor,        # (B, T, hidden_dim)
        cspec: torch.Tensor,       # (B, 2, nf, T)  complex spectrogram (real/imag)
    ) -> torch.Tensor:
        B, _, nf, T_frames = cspec.shape

        # --- magnitude mask branch (fast, stable) ---
        mask = torch.tanh(self.mask_proj(feat))              # (B, T, nf*2)
        mask = mask.view(B, T_frames, 2, nf).permute(0, 2, 3, 1)  # (B, 2, nf, T)
        masked = cspec * (1.0 + mask)                        # residual gating

        # --- deep filter branch (expressive) ---
        taps = self.tap_proj(feat)                           # (B, T, nf*order*2)
        taps = taps.view(B, T_frames, self.n_freqs, self.order, 2)
        taps = taps.permute(0, 3, 2, 1, 4)                  # (B, order, nf, T, 2)

        # Convolve taps along time dimension per subband
        # Shift spectrogram: stack [t-order+1 … t] for each t (causal)
        cspec_r = cspec[:, 0]   # (B, nf, T)
        cspec_i = cspec[:, 1]
        frames_r = self._causal_stack(cspec_r, self.order)  # (B, nf, T, order)
        frames_i = self._causal_stack(cspec_i, self.order)

        # Apply taps: sum over order dim
        t_r = taps[..., 0]  # (B, order, nf, T)
        t_i = taps[..., 1]
        # Complex multiply then sum: (a+jb)(c+jd) = ac-bd + j(ad+bc)
        frames_r = frames_r.permute(0, 1, 3, 2)   # (B, nf, order, T)
        frames_i = frames_i.permute(0, 1, 3, 2)
        t_r = t_r.permute(0, 2, 1, 3)             # (B, nf, order, T)
        t_i = t_i.permute(0, 2, 1, 3)

        df_r = (frames_r * t_r - frames_i * t_i).sum(dim=2)   # (B, nf, T)
        df_i = (frames_r * t_i + frames_i * t_r).sum(dim=2)
        df_out = torch.stack([df_r, df_i], dim=1)              # (B, 2, nf, T)

        # Blend mask branch and deep filter branch
        return 0.5 * masked + 0.5 * df_out

    @staticmethod
    def _causal_stack(x: torch.Tensor, order: int) -> torch.Tensor:
        """Stack `order` previous frames (causal) → (B, nf, T, order)."""
        padded = F.pad(x, (order - 1, 0))                         # left-pad time
        frames = padded.unfold(dimension=2, size=order, step=1)   # (B, nf, T, order)
        return frames


# ---------------------------------------------------------------------------
# Full streaming enhancer
# ---------------------------------------------------------------------------

class StreamingEnhancer(nn.Module):
    """
    End-to-end causal speech enhancement model.

    Signal flow:
        waveform → STFT → [real, imag] stacked
            → CRN encoder
            → flatten freq → Streaming Conformer
            → CRN decoder
            → Deep Filter head
            → iSTFT → enhanced waveform
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        fft_size: int = 512,
        hop_size: int = 160,       # 10ms @ 16kHz
        win_size: int = 512,
        crn_channels: List[int] = (16, 32, 64, 128),
        conformer_dim: int = 256,
        conformer_heads: int = 4,
        conformer_layers: int = 4,
        conformer_ff_mult: int = 4,
        conv_kernel: int = 31,
        deep_filter_order: int = 5,
        dropout: float = 0.1,
        use_gru: bool = False,     # True = GRU bottleneck (CPU-friendly); False = Conformer (GPU)
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        self.use_gru = use_gru

        self.stft = STFT(fft_size, hop_size, win_size)

        n_freqs = fft_size // 2 + 1        # 257 for fft=512

        self.encoder = CRNEncoder(in_ch=2, channels=list(crn_channels))

        # After stride-2 freq downsampling per encoder layer
        enc_freq = n_freqs
        for _ in crn_channels:
            enc_freq = math.ceil(enc_freq / 2)
        enc_flat = crn_channels[-1] * enc_freq

        self.input_proj = nn.Linear(enc_flat, conformer_dim)

        if use_gru:
            # Stacked causal GRU — O(T) vs O(T²) for attention, much faster on CPU
            self.conformer = nn.GRU(
                conformer_dim, conformer_dim,
                num_layers=conformer_layers, batch_first=True,
                dropout=dropout if conformer_layers > 1 else 0.0,
                bidirectional=False,
            )
        else:
            self.conformer = nn.Sequential(*[
                CausalConformerBlock(
                    conformer_dim, conformer_heads,
                    conformer_ff_mult, conv_kernel, dropout
                )
                for _ in range(conformer_layers)
            ])

        self.output_proj = nn.Linear(conformer_dim, enc_flat)

        # Reshape back to (B, C, T, F) before decoder
        self._enc_channels = crn_channels[-1]
        self._enc_freq = enc_freq

        self.decoder = CRNDecoder(
            channels=list(reversed(crn_channels)), out_ch=2
        )

        # The decoder output is (B, 2, T, F) but we need (B, 2, n_freqs, T)
        # We do a final projection to n_freqs
        self.freq_proj = nn.Conv2d(2, 2, kernel_size=1)

        self.deep_filter = DeepFilterHead(
            hidden_dim=conformer_dim,
            n_freqs=n_freqs,
            order=deep_filter_order,
        )

        self._n_freqs = n_freqs

    # ------------------------------------------------------------------
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        waveform: (B, T_samples)
        returns:  (B, T_samples) enhanced waveform (same length)
        """
        # STFT
        cspec = self.stft.complex_transform(waveform)   # (B, 2, nf, N_frames)
        B, _, nf, N = cspec.shape

        # CRN encoder — treat freq as spatial H, time as W
        x = cspec.permute(0, 1, 3, 2)   # (B, 2, N, nf)
        enc_out, skips = self.encoder(x)   # (B, C, N', nf')

        # Flatten freq for Conformer
        _, C, Np, Fp = enc_out.shape
        feat = enc_out.permute(0, 2, 1, 3).reshape(B, Np, C * Fp)  # (B, N', C*nf')
        feat = self.input_proj(feat)         # (B, N', conformer_dim)

        # Bottleneck: GRU (CPU-fast) or Conformer (GPU-quality)
        if self.use_gru:
            feat, _ = self.conformer(feat)  # GRU returns (output, hidden)
        else:
            feat = self.conformer(feat)     # Sequential of ConformerBlocks

        # Upsample N' → N so deep filter aligns with the full-length spectrum
        feat_full = F.interpolate(
            feat.transpose(1, 2), size=N, mode="linear", align_corners=False
        ).transpose(1, 2)                    # (B, N, conformer_dim)

        # Decoder path: reconstruct (B, 2, N, nf)
        dec_in = self.output_proj(feat)      # (B, N', C*nf')
        dec_in = dec_in.reshape(B, Np, C, Fp).permute(0, 2, 1, 3)  # (B, C, N', nf')
        dec_out = self.decoder(dec_in, skips)   # (B, 2, N, nf_orig)

        # Permute back to (B, 2, nf, N) for iSTFT
        dec_spec = dec_out.permute(0, 1, 3, 2)  # (B, 2, nf, N)

        # Trim freq axis to match original nf
        if dec_spec.shape[2] != nf:
            dec_spec = dec_spec[:, :, :nf, :N]

        # Deep filter: blend decoder output with original spectrum
        enhanced_spec = self.deep_filter(feat_full, dec_spec)  # (B, 2, nf, N)

        # iSTFT
        enhanced = self.stft.inverse_complex(enhanced_spec)

        # Match output length to input
        target_len = waveform.shape[-1]
        if enhanced.shape[-1] > target_len:
            enhanced = enhanced[..., :target_len]
        elif enhanced.shape[-1] < target_len:
            enhanced = F.pad(enhanced, (0, target_len - enhanced.shape[-1]))

        return enhanced

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Streaming state wrapper (chunk-by-chunk inference)
# ---------------------------------------------------------------------------

class StreamingState:
    """
    Wraps StreamingEnhancer for real-time chunk-by-chunk processing.

    Usage:
        state = StreamingState(model, chunk_samples=320, lookahead_samples=320)
        for chunk in audio_chunks:
            enhanced_chunk = state.process(chunk)
    """

    def __init__(
        self,
        model: StreamingEnhancer,
        chunk_samples: int = 320,       # 20ms @ 16kHz
        lookahead_samples: int = 320,   # 20ms lookahead
        device: torch.device = torch.device("cpu"),
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.chunk_samples = chunk_samples
        self.lookahead = lookahead_samples
        self._buffer = torch.zeros(1, lookahead_samples, device=device)

    @torch.no_grad()
    def process(self, chunk: torch.Tensor) -> torch.Tensor:
        """
        chunk: (chunk_samples,) or (1, chunk_samples) float32
        returns: (chunk_samples,) enhanced audio
        """
        if chunk.dim() == 1:
            chunk = chunk.unsqueeze(0)
        chunk = chunk.to(self.device)

        # Prepend lookahead buffer (already-seen audio) to give context
        input_audio = torch.cat([self._buffer, chunk], dim=1)  # (1, lookahead+chunk)
        enhanced = self.model(input_audio)

        # Advance buffer
        self._buffer = chunk

        # Return only the new chunk portion (discard lookahead prefix)
        return enhanced[0, self.lookahead:]

    def reset(self):
        self._buffer.zero_()


if __name__ == "__main__":
    model = StreamingEnhancer()
    print(f"Parameters: {model.param_count():,}")
    audio = torch.randn(2, 16000)   # 2 batch, 1 second
    out = model(audio)
    print(f"Input:  {audio.shape}")
    print(f"Output: {out.shape}")
