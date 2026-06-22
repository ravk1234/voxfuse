"""
Generate teacher-enhanced audio from a pre-trained UniPASE or GAP-URGENet model.

These outputs become the distillation targets for the student training.
Run this once on your clean speech corpus (after applying URGENT distortions)
and save the results to --output_dir.

The student never sees the teacher weights — only the enhanced waveforms.
This allows training the student on CPU/consumer GPU without needing to run
the heavy teacher at training time.

Usage:
    # Using UniPASE (expects a local clone of the UniPASE repo):
    python generate_teacher_outputs.py \\
        --teacher unipase \\
        --teacher_ckpt /path/to/unipase/model.pt \\
        --input_dir /data/dns5/noisy \\
        --output_dir /data/teacher_outputs \\
        --batch_size 8

    # Using a generic HuggingFace model as teacher (e.g. SpeechBrain, etc.):
    python generate_teacher_outputs.py \\
        --teacher hf \\
        --teacher_ckpt "speechbrain/metricgan-plus-voicebank" \\
        --input_dir /data/dns5/noisy \\
        --output_dir /data/teacher_outputs
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from math import gcd

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")


# ---------------------------------------------------------------------------
# Teacher interfaces
# ---------------------------------------------------------------------------

class TeacherBase:
    """Abstract interface for a teacher model."""

    def __call__(self, noisy: torch.Tensor, sample_rate: int = 16_000) -> torch.Tensor:
        """noisy: (B, T) → enhanced: (B, T)"""
        raise NotImplementedError


class HuggingFaceTeacher(TeacherBase):
    """
    Wraps any SpeechBrain or HuggingFace pipeline that accepts raw waveforms.

    Tested with:
      - speechbrain/metricgan-plus-voicebank
      - SpeechBrain SEGAN
    """

    def __init__(self, model_name_or_path: str):
        try:
            from speechbrain.inference.enhancement import SpectralMaskEnhancement
            self.model = SpectralMaskEnhancement.from_hparams(
                source=model_name_or_path, savedir=f"/tmp/sb_{model_name_or_path.replace('/', '_')}"
            )
        except ImportError:
            raise ImportError("SpeechBrain required: pip install speechbrain")

    @torch.no_grad()
    def __call__(self, noisy: torch.Tensor, sample_rate: int = 16_000) -> torch.Tensor:
        enhanced = []
        for i in range(noisy.shape[0]):
            wav = noisy[i].unsqueeze(0)
            out = self.model.enhance_batch(wav, lengths=torch.ones(1))
            enhanced.append(out.squeeze(0))
        return torch.stack(enhanced)


class UniPASETeacher(TeacherBase):
    """
    Stub for UniPASE teacher — fill in once you have the model checkpoint.

    UniPASE architecture:
        WavLM encoder → Adapter → Neural vocoder (HiFi-GAN) → PostNet

    The model checkpoint and inference code come from the URGENT 2026 repo.
    This stub shows the expected interface.
    """

    def __init__(self, checkpoint_path: str, device: torch.device = torch.device("cpu")):
        self.device = device
        log.info(f"Loading UniPASE from {checkpoint_path}")
        # TODO: replace with actual UniPASE import once repo is available
        # from unipase.inference import UniPASEModel
        # self.model = UniPASEModel.from_pretrained(checkpoint_path).to(device).eval()
        raise NotImplementedError(
            "UniPASE teacher requires the UniPASE repository. "
            "Clone it, install dependencies, then uncomment the import above.\n"
            "See: https://github.com/urgent-challenge/urgent2026_challenge"
        )

    @torch.no_grad()
    def __call__(self, noisy: torch.Tensor, sample_rate: int = 16_000) -> torch.Tensor:
        noisy = noisy.to(self.device)
        return self.model(noisy)   # noqa: F821


class GAPURGENetTeacher(TeacherBase):
    """
    Stub for GAP-URGENet teacher.

    GAP-URGENet architecture:
        Predictive branch (CRN/spectrogram enhancement)
        Generative branch (SSL + vocoder)
        Fusion module
        Bandwidth extension

    Fill in once the paper's code is released.
    """

    def __init__(self, checkpoint_path: str, device: torch.device = torch.device("cpu")):
        self.device = device
        raise NotImplementedError(
            "GAP-URGENet teacher code is not yet publicly released. "
            "Watch https://github.com/urgent-challenge for the release."
        )

    @torch.no_grad()
    def __call__(self, noisy: torch.Tensor, sample_rate: int = 16_000) -> torch.Tensor:
        noisy = noisy.to(self.device)
        return self.model(noisy)   # noqa: F821


# ---------------------------------------------------------------------------
# Generation loop
# ---------------------------------------------------------------------------

def generate(
    teacher: TeacherBase,
    input_dir: Path,
    output_dir: Path,
    sample_rate: int = 16_000,
    batch_size: int = 4,
    device: torch.device = torch.device("cpu"),
):
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.rglob("*.wav"))
    log.info(f"Found {len(files)} files in {input_dir}")

    for i in range(0, len(files), batch_size):
        batch_files = files[i: i + batch_size]
        wavs = []
        lengths = []
        for f in batch_files:
            arr, sr = sf.read(str(f), dtype="float32", always_2d=True)
            arr = arr.mean(axis=1)
            if sr != sample_rate:
                g = gcd(sample_rate, sr)
                arr = resample_poly(arr, sample_rate // g, sr // g).astype(np.float32)
            wavs.append(torch.from_numpy(arr))
            lengths.append(arr.shape[0])

        max_len = max(lengths)
        padded = torch.stack([
            torch.nn.functional.pad(w, (0, max_len - w.shape[-1]))
            for w in wavs
        ])

        enhanced = teacher(padded.to(device), sample_rate=sample_rate)
        enhanced = enhanced.cpu()

        for j, (f, orig_len) in enumerate(zip(batch_files, lengths)):
            out_path = output_dir / f.name
            sf.write(str(out_path), enhanced[j, :orig_len].numpy(), sample_rate)

        log.info(f"Processed {min(i + batch_size, len(files))}/{len(files)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate teacher enhanced outputs")
    parser.add_argument("--teacher", choices=["unipase", "gap-urgenet", "hf"], required=True)
    parser.add_argument("--teacher_ckpt", required=True,
                        help="Path to checkpoint or HuggingFace model ID")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sample_rate", type=int, default=16_000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    if args.teacher == "unipase":
        teacher = UniPASETeacher(args.teacher_ckpt, device)
    elif args.teacher == "gap-urgenet":
        teacher = GAPURGENetTeacher(args.teacher_ckpt, device)
    else:
        teacher = HuggingFaceTeacher(args.teacher_ckpt)

    generate(
        teacher,
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        sample_rate=args.sample_rate,
        batch_size=args.batch_size,
        device=device,
    )


if __name__ == "__main__":
    main()
