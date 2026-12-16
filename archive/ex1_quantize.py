"""Exercise 1, Step 4: quantize the encoders to INT8 on AI Hub and score them on the device.

Calibration: put ~100 JPEG photos in calib/ that are NOT in your test set
(for ILIAS, e.g. images of objects you did not select). More (500-1000) is better.

Usage:
  python ex1_quantize.py                 # INT8 accuracy measured on the device
  python ex1_quantize.py --fp32_too      # also measure FP32 on the device, for comparison
Latency: see the INT8 profile jobs on the AI Hub website.
"""

import argparse
import glob

import numpy as np
import qai_hub as hub
from transformers import CLIPTokenizer

from ex1_baseline import NAME, fmt, load, read_csvs, score
from ex1_compile import GALLERY_SPECS, QUERY_SPECS, device, traced_encoders

CLASSES = ["mug", "tumbler", "backpack", "keys", "earbuds", "sneakers"]


def ids_of(tok, name):
    return tok(name, padding="max_length", max_length=77,
               return_tensors="np").input_ids.astype(np.int32)


def compile_model(model, specs, name, quantize_with=None):
    """Compile to TFLite; if quantize_with is calibration data, quantize to INT8 first."""
    if quantize_with is not None:
        onnx = hub.submit_compile_job(model=model, device=device(), input_specs=specs,
                                      options="--target_runtime onnx", name=name + "_onnx")
        q = hub.submit_quantize_job(model=onnx.get_target_model(),
                                    calibration_data=quantize_with,
                                    weights_dtype=hub.QuantizeDtype.INT8,
                                    activations_dtype=hub.QuantizeDtype.INT8, name=name)
        model, specs = q.get_target_model(), None
    c = hub.submit_compile_job(model=model, device=device(), input_specs=specs,
                               options="--target_runtime tflite", name=name)
    hub.submit_profile_job(model=c.get_target_model(), device=device(), name=name)
    return c.get_target_model()


def on_device(model, inputs, name):
    job = hub.submit_inference_job(model=model, device=device(), inputs=inputs, name=name)
    out = job.download_output_data()
    e = np.concatenate(list(out.values())[0]).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def evaluate(q_model, g_model, tok, root, tag):
    queries, labels = read_csvs(root)
    G = on_device(g_model, dict(image=[load(f"{root}/gallery/{r['image']}").numpy()
                                       for r in labels]), tag + "_gallery")
    Q = on_device(q_model, dict(
        image=[load(f"{root}/queries/{q['query_image']}").numpy() for q in queries],
        input_ids=[ids_of(tok, q["class_name"]) for q in queries]), tag + "_query")
    print(f"{tag} on device: {fmt(score(Q, G, queries, labels))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="ex1_data")
    ap.add_argument("--calib_dir", default="calib")
    ap.add_argument("--fp32_too", action="store_true")
    args = ap.parse_args()

    tok = CLIPTokenizer.from_pretrained(NAME)
    calib = [load(p).numpy() for p in sorted(glob.glob(f"{args.calib_dir}/*.jpg"))]
    if not calib:
        raise SystemExit(f"No .jpg files in {args.calib_dir}/: add ~100 calibration photos.")
    print(f"{len(calib)} calibration images")
    q_calib = dict(image=calib, input_ids=[ids_of(tok, CLASSES[i % len(CLASSES)])
                                           for i in range(len(calib))])
    g_calib = dict(image=calib)

    q_traced, g_traced = traced_encoders()
    q_int8 = compile_model(q_traced, QUERY_SPECS, "query_int8", q_calib)
    g_int8 = compile_model(g_traced, GALLERY_SPECS, "gallery_int8", g_calib)
    evaluate(q_int8, g_int8, tok, args.root, "INT8")

    if args.fp32_too:
        q_fp32 = compile_model(q_traced, QUERY_SPECS, "query_fp32")
        g_fp32 = compile_model(g_traced, GALLERY_SPECS, "gallery_fp32")
        evaluate(q_fp32, g_fp32, tok, args.root, "FP32")


if __name__ == "__main__":
    main()