"""
Export the trained streaming enhancer to ONNX for deployment.

The ONNX model is fully causal and processes fixed-size chunks.
After export you can:
  - Run on ONNX Runtime (CPU/GPU) for server deployment
  - Convert to TFLite for mobile
  - Quantise to INT8 for further speedup

Usage:
    python export_onnx.py --checkpoint checkpoints/best.pt --output model.onnx
    python export_onnx.py --checkpoint checkpoints/best.pt --output model.onnx --quantize
"""

import argparse
import torch
from pathlib import Path
from models.student import StreamingEnhancer


def export(checkpoint_path: str, output_path: str, quantize: bool = False):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})

    model = StreamingEnhancer(
        sample_rate=cfg.get("sample_rate", 16_000),
        fft_size=cfg.get("fft_size", 512),
        hop_size=cfg.get("hop_size", 160),
        win_size=cfg.get("win_size", 512),
        crn_channels=cfg.get("crn_channels", [16, 32, 64, 128]),
        conformer_dim=cfg.get("conformer_dim", 256),
        conformer_heads=cfg.get("conformer_heads", 4),
        conformer_layers=cfg.get("conformer_layers", 4),
        conformer_ff_mult=cfg.get("conformer_ff_mult", 4),
        conv_kernel=cfg.get("conv_kernel", 31),
        deep_filter_order=cfg.get("deep_filter_order", 5),
    ).eval()
    model.load_state_dict(ckpt["model"])

    # 20ms chunk at 16kHz = 320 samples
    sample_rate = cfg.get("sample_rate", 16_000)
    chunk_samples = sample_rate // 50   # 20ms
    dummy = torch.randn(1, chunk_samples)

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["noisy_audio"],
        output_names=["enhanced_audio"],
        dynamic_axes={
            "noisy_audio": {0: "batch", 1: "samples"},
            "enhanced_audio": {0: "batch", 1: "samples"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported to {output_path}")
    print(f"Parameters: {model.param_count():,}")

    if quantize:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            q_path = output_path.replace(".onnx", "_int8.onnx")
            quantize_dynamic(output_path, q_path, weight_type=QuantType.QInt8)
            print(f"INT8 quantised model → {q_path}")
        except ImportError:
            print("onnxruntime not installed — skipping quantisation")

    # Verify export
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
        out = sess.run(None, {"noisy_audio": dummy.numpy()})
        print(f"ONNX inference OK — output shape: {out[0].shape}")
    except ImportError:
        print("onnxruntime not installed — skipping verification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="model.onnx")
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.quantize)
