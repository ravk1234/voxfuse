"""
Loss functions for training the streaming enhancer.

Training losses:
  1. Multi-resolution STFT (MR-STFT) — perceptual spectral similarity
  2. SI-SNR — signal-level fidelity
  3. Teacher distillation — match enhanced output from UniPASE / GAP-URGENet
  4. WavLM feature loss — match speech representations (semantic alignment)

The distillation loss is only active when a teacher produces output in the
same training batch. In early training, use MR-STFT + SI-SNR against clean
targets. As distillation data becomes available, blend in teacher loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Multi-resolution STFT loss
# ---------------------------------------------------------------------------

class STFTLoss(nn.Module):
    def __init__(self, fft_size: int, hop_size: int, win_size: int):
        super().__init__()
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.win_size = win_size
        window = torch.hann_window(win_size)
        self.register_buffer("window", window)

    def _stft(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            x, n_fft=self.fft_size, hop_length=self.hop_size,
            win_length=self.win_size, window=self.window,
            return_complex=True,
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p_spec = self._stft(pred)
        t_spec = self._stft(target)

        p_mag = p_spec.abs()
        t_mag = t_spec.abs()

        # Spectral convergence loss
        sc = torch.norm(t_mag - p_mag, p="fro", dim=(-2, -1)) / (
            torch.norm(t_mag, p="fro", dim=(-2, -1)) + 1e-8
        )

        # Log magnitude loss
        log_mag = F.l1_loss(
            torch.log(p_mag + 1e-7), torch.log(t_mag + 1e-7)
        )

        return sc.mean(), log_mag


class MultiResolutionSTFTLoss(nn.Module):
    """
    Average STFT losses across multiple resolutions for perceptual coverage.
    Default resolutions cover from fine-grained (512) to coarse (2048).
    """

    _RESOLUTIONS = [
        (512,  128, 512),
        (1024, 256, 1024),
        (2048, 512, 2048),
    ]

    def __init__(self, resolutions: Optional[list] = None, sc_weight: float = 1.0, mag_weight: float = 1.0):
        super().__init__()
        res = resolutions or self._RESOLUTIONS
        self.losses = nn.ModuleList([STFTLoss(f, h, w) for f, h, w in res])
        self.sc_weight = sc_weight
        self.mag_weight = mag_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = torch.tensor(0.0, device=pred.device)
        for loss_fn in self.losses:
            sc, lm = loss_fn(pred.reshape(-1, pred.shape[-1]),
                             target.reshape(-1, target.shape[-1]))
            total = total + self.sc_weight * sc + self.mag_weight * lm
        return total / len(self.losses)


# ---------------------------------------------------------------------------
# SI-SNR loss
# ---------------------------------------------------------------------------

class SISNRLoss(nn.Module):
    """Scale-invariant signal-to-noise ratio loss (negative SI-SNR)."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred - pred.mean(dim=-1, keepdim=True)
        target = target - target.mean(dim=-1, keepdim=True)

        dot = (pred * target).sum(dim=-1, keepdim=True)
        s_target = dot * target / (target.pow(2).sum(dim=-1, keepdim=True) + self.eps)
        e_noise = pred - s_target

        si_snr = 10 * torch.log10(
            s_target.pow(2).sum(dim=-1) / (e_noise.pow(2).sum(dim=-1) + self.eps) + self.eps
        )
        return -si_snr.mean()


# ---------------------------------------------------------------------------
# Distillation loss — match teacher enhanced output
# ---------------------------------------------------------------------------

class DistillationLoss(nn.Module):
    """
    Match the student's output waveform / spectrogram to the teacher's output.

    The teacher (UniPASE / GAP-URGENet) runs offline and produces enhanced
    audio that serves as soft targets. We minimise waveform L1 + spectral L1.

    This is more stable than matching intermediate representations because:
    - Teacher and student have completely different architectures
    - Output waveform is always well-aligned
    - Perceptual content is what matters, not feature positions
    """

    def __init__(self, mr_stft_weight: float = 1.0, waveform_weight: float = 0.5):
        super().__init__()
        self.mr_stft = MultiResolutionSTFTLoss()
        self.waveform_weight = waveform_weight
        self.mr_stft_weight = mr_stft_weight

    def forward(self, student_out: torch.Tensor, teacher_out: torch.Tensor) -> torch.Tensor:
        # Trim to shortest length (teacher may differ slightly)
        min_len = min(student_out.shape[-1], teacher_out.shape[-1])
        s = student_out[..., :min_len]
        t = teacher_out[..., :min_len].detach()   # teacher is frozen

        wav_loss = F.l1_loss(s, t)
        spec_loss = self.mr_stft(s, t)
        return self.waveform_weight * wav_loss + self.mr_stft_weight * spec_loss


# ---------------------------------------------------------------------------
# WavLM feature loss — semantic alignment
# ---------------------------------------------------------------------------

class WavLMFeatureLoss(nn.Module):
    """
    Align the student's output with WavLM intermediate representations.

    WavLM captures linguistic content that purely spectral losses miss.
    Minimising this loss pushes the student toward producing speech that
    sounds phonetically correct, not just spectrally similar.

    This loss is optional — it requires downloading WavLM-Base (~360MB).
    Set enabled=False in config to skip.
    """

    def __init__(self, model_name: str = "microsoft/wavlm-base", layer: int = 6):
        super().__init__()
        self.layer = layer
        self._model = None
        self._model_name = model_name
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        try:
            from transformers import WavLMModel
            self._model = WavLMModel.from_pretrained(self._model_name)
            self._model.eval()
            for p in self._model.parameters():
                p.requires_grad_(False)
            self._loaded = True
        except ImportError:
            raise ImportError(
                "transformers package required for WavLMFeatureLoss. "
                "Install with: pip install transformers"
            )

    def _extract(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (B, T) → features: (B, T', D)"""
        self._model = self._model.to(wav.device)
        out = self._model(wav, output_hidden_states=True)
        return out.hidden_states[self.layer]    # (B, T', 768)

    def forward(self, student_out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self._load()
        min_len = min(student_out.shape[-1], target.shape[-1])
        s_feat = self._extract(student_out[..., :min_len])
        t_feat = self._extract(target[..., :min_len])
        return F.mse_loss(s_feat, t_feat.detach())


# ---------------------------------------------------------------------------
# Combined training loss
# ---------------------------------------------------------------------------

class EnhancementLoss(nn.Module):
    """
    Unified loss for distillation training.

    Phases:
      phase 1 (no teacher): mr_stft + si_snr against clean reference
      phase 2 (with teacher): + distillation loss against teacher output
      phase 3 (full): + wavlm feature loss (if enabled)
    """

    def __init__(
        self,
        mr_stft_weight: float = 1.0,
        si_snr_weight: float = 0.5,
        distill_weight: float = 1.0,
        wavlm_weight: float = 0.2,
        use_wavlm: bool = False,
    ):
        super().__init__()
        self.mr_stft = MultiResolutionSTFTLoss()
        self.si_snr = SISNRLoss()
        self.distill = DistillationLoss()
        self.wavlm = WavLMFeatureLoss() if use_wavlm else None

        self.mr_stft_weight = mr_stft_weight
        self.si_snr_weight = si_snr_weight
        self.distill_weight = distill_weight
        self.wavlm_weight = wavlm_weight

    def forward(
        self,
        student_out: torch.Tensor,
        clean: torch.Tensor,
        teacher_out: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        min_len = min(student_out.shape[-1], clean.shape[-1])
        s = student_out[..., :min_len]
        c = clean[..., :min_len]

        losses: Dict[str, torch.Tensor] = {}
        losses["mr_stft"] = self.mr_stft(s, c)
        losses["si_snr"] = self.si_snr(s, c)

        total = (
            self.mr_stft_weight * losses["mr_stft"]
            + self.si_snr_weight * losses["si_snr"]
        )

        if teacher_out is not None:
            losses["distill"] = self.distill(student_out, teacher_out)
            total = total + self.distill_weight * losses["distill"]

        if self.wavlm is not None:
            losses["wavlm"] = self.wavlm(s, c)
            total = total + self.wavlm_weight * losses["wavlm"]

        losses["total"] = total
        return losses
