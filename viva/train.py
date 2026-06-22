"""
Training script for the streaming speech enhancer.

Usage:
    python train.py --config config.yaml

Or with inline overrides (omegaconf-style):
    python train.py clean_dir=/data/dns5/clean noise_dir=/data/dns5/noise \\
                    teacher_dir=/data/teacher_outputs batch_size=32

Training phases:
    Phase 1: MR-STFT + SI-SNR against clean reference (no teacher needed)
    Phase 2: + distillation loss against pre-computed teacher outputs
    Phase 3: + WavLM feature loss (optional, requires ~2GB extra VRAM)

The teacher (UniPASE / GAP-URGENet) is NOT trained here — it produces
pre-enhanced audio offline which is stored in teacher_dir.
See scripts/generate_teacher_outputs.py for that step.
"""

import argparse
import logging
import os
import time
import warnings
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from omegaconf import OmegaConf, DictConfig

from models.student import StreamingEnhancer
from losses.losses import EnhancementLoss
from data.dataset import build_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default config
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    # Data
    "clean_dir": "data/clean",
    "noise_dir": None,
    "rir_dir": None,
    "teacher_dir": None,          # pre-computed teacher outputs
    "sample_rate": 16_000,
    "clip_duration_s": 4.0,
    "batch_size": 16,
    "num_workers": 4,
    "val_split": 0.05,

    # Model
    "fft_size": 512,
    "hop_size": 160,
    "win_size": 512,
    "crn_channels": [16, 32, 64, 128],
    "conformer_dim": 256,
    "conformer_heads": 4,
    "conformer_layers": 4,
    "conformer_ff_mult": 4,
    "conv_kernel": 31,
    "deep_filter_order": 5,
    "dropout": 0.1,
    "use_gru": False,    # True for CPU training, False for GPU (Conformer)

    # Loss weights
    "mr_stft_weight": 1.0,
    "si_snr_weight": 0.5,
    "distill_weight": 1.0,
    "wavlm_weight": 0.2,
    "use_wavlm": False,

    # Optimiser
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "warmup_steps": 2000,
    "max_grad_norm": 5.0,

    # Training
    "epochs": 100,
    "save_every": 5,
    "log_every": 100,

    # Paths
    "checkpoint_dir": "checkpoints",
    "resume": None,
}


# ---------------------------------------------------------------------------
# LR scheduler: linear warmup + cosine decay
# ---------------------------------------------------------------------------

class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        step = self._step_count
        if step < self.warmup_steps:
            factor = step / max(1, self.warmup_steps)
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            import math
            factor = max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        return [max(self.min_lr, base_lr * factor) for base_lr in self.base_lrs]


# ---------------------------------------------------------------------------
# Train / validate one epoch
# ---------------------------------------------------------------------------

def train_epoch(
    model: StreamingEnhancer,
    loader: torch.utils.data.DataLoader,
    loss_fn: EnhancementLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    max_grad_norm: float,
    log_every: int,
    epoch: int,
) -> Dict[str, float]:
    model.train()
    totals: Dict[str, float] = {}
    n_batches = 0

    for step, batch in enumerate(loader):
        noisy = batch["noisy"].to(device)
        clean = batch["clean"].to(device)
        teacher = batch.get("teacher")
        if teacher is not None:
            teacher = teacher.to(device)

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            enhanced = model(noisy)
            losses = loss_fn(enhanced, clean, teacher)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v.item()
        n_batches += 1

        if (step + 1) % log_every == 0:
            lr = scheduler.get_last_lr()[0]
            loss_str = "  ".join(f"{k}={v / n_batches:.4f}" for k, v in totals.items())
            log.info(f"epoch {epoch}  step {step+1}/{len(loader)}  lr={lr:.2e}  {loss_str}")

    return {k: v / max(1, n_batches) for k, v in totals.items()}


@torch.no_grad()
def validate(
    model: StreamingEnhancer,
    loader: torch.utils.data.DataLoader,
    loss_fn: EnhancementLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {}
    n_batches = 0

    for batch in loader:
        noisy = batch["noisy"].to(device)
        clean = batch["clean"].to(device)
        teacher = batch.get("teacher")
        if teacher is not None:
            teacher = teacher.to(device)

        enhanced = model(noisy)
        losses = loss_fn(enhanced, clean, teacher)

        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v.item()
        n_batches += 1

    return {k: v / max(1, n_batches) for k, v in totals.items()}


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(model, optimizer, scheduler, epoch, val_losses, cfg, path: str):
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "val_losses": val_losses,
        "config": OmegaConf.to_container(cfg),
    }, path)
    log.info(f"Saved checkpoint → {path}")


def load_checkpoint(path: str, model, optimizer, scheduler):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    args, overrides = parser.parse_known_args()

    cfg = OmegaConf.create(DEFAULT_CONFIG)
    if args.config:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(args.config))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    log.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    if device.type == "cuda":
        # TF32 gives ~3x speedup on Ampere/Ada (L4, A100, H100) with negligible quality loss
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        log.info(f"TF32 enabled on {torch.cuda.get_device_name(0)}")

    # Data
    train_loader, val_loader = build_dataloaders(
        clean_dir=cfg.clean_dir,
        noise_dir=cfg.noise_dir,
        rir_dir=cfg.rir_dir,
        teacher_dir=cfg.teacher_dir,
        sample_rate=cfg.sample_rate,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        val_split=cfg.val_split,
    )
    log.info(f"Train batches: {len(train_loader)}  Val batches: {len(val_loader)}")

    # Model
    model = StreamingEnhancer(
        sample_rate=cfg.sample_rate,
        fft_size=cfg.fft_size,
        hop_size=cfg.hop_size,
        win_size=cfg.win_size,
        crn_channels=list(cfg.crn_channels),
        conformer_dim=cfg.conformer_dim,
        conformer_heads=cfg.conformer_heads,
        conformer_layers=cfg.conformer_layers,
        conformer_ff_mult=cfg.conformer_ff_mult,
        conv_kernel=cfg.conv_kernel,
        deep_filter_order=cfg.deep_filter_order,
        dropout=cfg.dropout,
        use_gru=cfg.use_gru,
    ).to(device)
    log.info(f"Model parameters: {model.param_count():,}")

    # Loss
    loss_fn = EnhancementLoss(
        mr_stft_weight=cfg.mr_stft_weight,
        si_snr_weight=cfg.si_snr_weight,
        distill_weight=cfg.distill_weight,
        wavlm_weight=cfg.wavlm_weight,
        use_wavlm=cfg.use_wavlm,
    ).to(device)

    # Optimiser
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    total_steps = cfg.epochs * len(train_loader)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scheduler = WarmupCosineScheduler(optimizer, cfg.warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    start_epoch = 0
    if cfg.resume:
        start_epoch = load_checkpoint(cfg.resume, model, optimizer, scheduler)
        log.info(f"Resumed from epoch {start_epoch}")

    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        train_losses = train_epoch(
            model, train_loader, loss_fn, optimizer, scheduler, scaler,
            device, cfg.max_grad_norm, cfg.log_every, epoch,
        )
        val_losses = validate(model, val_loader, loss_fn, device)
        elapsed = time.time() - t0

        train_str = "  ".join(f"{k}={v:.4f}" for k, v in train_losses.items())
        val_str = "  ".join(f"{k}={v:.4f}" for k, v in val_losses.items())
        log.info(
            f"Epoch {epoch}/{cfg.epochs}  [{elapsed:.0f}s]  "
            f"train: {train_str}  |  val: {val_str}"
        )

        if (epoch + 1) % cfg.save_every == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_losses, cfg,
                os.path.join(cfg.checkpoint_dir, f"epoch_{epoch:04d}.pt"),
            )

        if val_losses["total"] < best_val_loss:
            best_val_loss = val_losses["total"]
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_losses, cfg,
                os.path.join(cfg.checkpoint_dir, "best.pt"),
            )
            log.info(f"  New best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
