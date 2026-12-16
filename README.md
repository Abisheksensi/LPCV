# Lightweight Segmentation with Linear Quantization

Runs `lraspp_mobilenet_v3_large` (MobileNetV3-Large + LR-ASPP) in FP32 and static linear INT8 using PyTorch FX Graph Mode Quantization.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Benchmark FP32 vs. INT8 on a synthetic input:

```bash
python segment_quantize.py
```

Run on an image and save the quantized segmentation mask:

```bash
python segment_quantize.py --image path/to/image.jpg --output mask_int8.png
```
