"""Run lightweight semantic segmentation (LRASPP-MobileNetV3) with PyTorch linear INT8 quantization."""

import argparse
import os
import platform
import time

import numpy as np
import torch
from PIL import Image
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torchvision.models.segmentation import (
    LRASPP_MobileNet_V3_Large_Weights,
    lraspp_mobilenet_v3_large,
)


def get_quant_backend() -> str:
    """Select the appropriate linear quantization backend for the host CPU."""
    arch = platform.machine().lower()
    return "qnnpack" if ("arm" in arch or "aarch64" in arch) else "fbgemm"


def get_model_size_mb(model: torch.nn.Module, tmp_path: str = "/tmp/_seg_model.pt") -> float:
    """Measure serialized model size in megabytes."""
    torch.save(model.state_dict(), tmp_path)
    size_mb = os.path.getsize(tmp_path) / (1024 * 1024)
    os.remove(tmp_path)
    return size_mb


def benchmark(model: torch.nn.Module, inp: torch.Tensor, runs: int = 10) -> float:
    """Return average inference latency in milliseconds."""
    with torch.no_grad():
        for _ in range(3):  # warmup
            model(inp)
        start = time.perf_counter()
        for _ in range(runs):
            model(inp)
        elapsed = time.perf_counter() - start
    return (elapsed / runs) * 1000.0


def load_input(image_path: str | None, weights: LRASPP_MobileNet_V3_Large_Weights) -> torch.Tensor:
    """Load and preprocess an image, or create a dummy tensor if no image is given."""
    if image_path is None:
        return torch.randn(1, 3, 520, 520)
    img = Image.open(image_path).convert("RGB")
    preprocess = weights.transforms()
    return preprocess(img).unsqueeze(0)


def save_mask(logits: torch.Tensor, output_path: str) -> None:
    """Save argmax segmentation mask as a grayscale PNG."""
    mask = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    # Scale class IDs for visibility
    vis = (mask * 12).clip(0, 255).astype(np.uint8)
    Image.fromarray(vis).save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight segmentation + linear INT8 quantization")
    parser.add_argument("--image", type=str, default=None, help="Optional path to input RGB image")
    parser.add_argument("--output", type=str, default="mask_int8.png", help="Output mask path when --image is set")
    parser.add_argument("--calib-steps", type=int, default=10, help="Number of calibration passes")
    args = parser.parse_args()

    weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
    fp32_model = lraspp_mobilenet_v3_large(weights=weights).eval()
    inp = load_input(args.image, weights)

    # Configure linear INT8 quantization
    backend = get_quant_backend()
    torch.backends.quantized.engine = backend
    qconfig_mapping = get_default_qconfig_mapping(backend)

    prepared = prepare_fx(fp32_model, qconfig_mapping, (inp,))
    with torch.no_grad():
        for _ in range(args.calib_steps):
            prepared(inp)
    int8_model = convert_fx(prepared)

    fp32_mb = get_model_size_mb(fp32_model)
    int8_mb = get_model_size_mb(int8_model)
    fp32_ms = benchmark(fp32_model, inp)
    int8_ms = benchmark(int8_model, inp)

    print(f"Backend: {backend}")
    print(f"FP32 size: {fp32_mb:.2f} MB | latency: {fp32_ms:.1f} ms")
    print(f"INT8 size: {int8_mb:.2f} MB | latency: {int8_ms:.1f} ms")

    if args.image is not None:
        with torch.no_grad():
            out = int8_model(inp)["out"]
        save_mask(out, args.output)
        print(f"Saved quantized segmentation mask to {args.output}")


if __name__ == "__main__":
    main()
