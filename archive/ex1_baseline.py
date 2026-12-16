"""Exercise 1, Step 2: zero-shot CLIP retrieval baseline (LPCVC 2027 Track 1 style).

Scores the test set in ex1_data/ with Recall@1/5/10 and mAP, for several alpha values.
Query embedding: q = alpha * image + (1 - alpha) * class-name text  (both L2-normalized).

Usage:
  python ex1_baseline.py                     # sweep alpha over 0.5, 0.7, 0.9, 1.0
  python ex1_baseline.py --alphas 1.0        # image only (use this for ILIAS)
  python ex1_baseline.py --root ex1_data_small
"""

import argparse
import csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score
from transformers import CLIPModel, CLIPTokenizer

NAME = "openai/clip-vit-base-patch32"
MEAN = torch.tensor([0.4815, 0.4578, 0.4082]).view(1, 3, 1, 1)
STD = torch.tensor([0.2686, 0.2613, 0.2758]).view(1, 3, 1, 1)


def prep(x):
    """Official input ([0,1], 1x3x512x512) -> CLIP's normalized 224x224."""
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


def pooled(out):
    """Pooled output of a CLIP tower, for any transformers version.

    Newer versions return an output object (with .pooler_output); with
    torchscript=True the towers return a plain tuple (pooled output at index 1).
    """
    return out.pooler_output if hasattr(out, "pooler_output") else out[1]


def image_features(clip, image):
    """Image -> CLIP image embedding (1 x 512), computed tower by tower."""
    return clip.visual_projection(pooled(clip.vision_model(pixel_values=prep(image))))


def text_features(clip, input_ids):
    """Token IDs -> CLIP text embedding (1 x 512), computed tower by tower."""
    return clip.text_projection(pooled(clip.text_model(input_ids=input_ids.long())))


class GalleryEncoder(nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.clip = clip

    def forward(self, image):
        return F.normalize(image_features(self.clip, image), dim=-1)


class QueryEncoder(nn.Module):
    def __init__(self, clip, alpha=0.7):
        super().__init__()
        self.clip, self.alpha = clip, alpha

    def forward(self, image, input_ids):
        v = F.normalize(image_features(self.clip, image), dim=-1)
        t = F.normalize(text_features(self.clip, input_ids), dim=-1)
        return F.normalize(self.alpha * v + (1 - self.alpha) * t, dim=-1)


def load(path):
    """Image file -> float32 tensor 1x3x512x512 in [0, 1] (no mean/std)."""
    img = Image.open(path).convert("RGB").resize((512, 512))
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def tokenize(tok, class_name):
    return tok(class_name, padding="max_length", max_length=77,
               return_tensors="pt").input_ids.int()


def read_csvs(root):
    with open(f"{root}/queries.csv", newline="") as f:
        queries = list(csv.DictReader(f))
    with open(f"{root}/labels.csv", newline="") as f:
        labels = list(csv.DictReader(f))
    return queries, labels


def score(Q, G, queries, labels):
    """Q: (num_queries, D), G: (num_gallery, D), both L2-normalized numpy arrays."""
    recalls, aps = {1: [], 5: [], 10: []}, []
    for qv, q in zip(Q, queries):
        s = G @ qv
        truth = np.array([r["object_id"] == q["object_id"] for r in labels])
        order = np.argsort(-s)
        for k in recalls:
            recalls[k].append(truth[order[:k]].any())
        aps.append(average_precision_score(truth, s))
    return {**{f"R@{k}": float(np.mean(v)) for k, v in recalls.items()},
            "mAP": float(np.mean(aps))}


def fmt(result):
    return "  ".join(f"{k}={v:.3f}" for k, v in result.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="ex1_data")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.7, 0.9, 1.0])
    args = ap.parse_args()

    clip = CLIPModel.from_pretrained(NAME).eval()
    tok = CLIPTokenizer.from_pretrained(NAME)
    g_enc = GalleryEncoder(clip)
    queries, labels = read_csvs(args.root)
    print(f"{len(queries)} queries, {len(labels)} gallery images")

    with torch.no_grad():
        # Gallery embeddings don't depend on alpha: compute them once.
        G = torch.cat([g_enc(load(f"{args.root}/gallery/{r['image']}")) for r in labels]).numpy()
        q_imgs = [load(f"{args.root}/queries/{q['query_image']}") for q in queries]
        q_ids = [tokenize(tok, q["class_name"]) for q in queries]

        for alpha in args.alphas:
            q_enc = QueryEncoder(clip, alpha)
            Q = torch.cat([q_enc(i, t) for i, t in zip(q_imgs, q_ids)]).numpy()
            print(f"alpha={alpha:.2f}  {fmt(score(Q, G, queries, labels))}")


if __name__ == "__main__":
    main()