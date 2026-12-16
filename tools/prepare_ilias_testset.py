#!/usr/bin/env python3
"""Build a small ILIAS evaluation set in the Exercise 1 layout.

Evaluation only: never train on the images this script writes.

Loads ONLY two ILIAS subsets from Hugging Face (vrg-prague/ilias):
  img_queries  ~1.2k query images on clean backgrounds
  core_db      ~4.7k positive images in real scenes
The distractor subsets (distractors_100m, mini_distractors) are never loaded.

Output (default folder: data/ex1_data/):
  queries/     <object_id>.jpg       one query image per object
  gallery/     <object_id>_<n>.jpg   every positive image of the selected objects
  queries.csv  object_id, query_image, class_name
  labels.csv   image, object_id
  id_map.csv   object_id, original_ilias_id
  bboxes.csv   image, x, y, w, h     (optional extra, for later use)

Usage:
  python tools/prepare_ilias_testset.py --inspect_only     # print schema and keys, write nothing
  python tools/prepare_ilias_testset.py                    # build the 100-object test set
  python tools/prepare_ilias_testset.py --num_objects 50 --output_dir data/ex1_data_small
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image

DATASET_NAME = "vrg-prague/ilias"
QUERY_CONFIG = "img_queries"
GALLERY_CONFIG = "core_db"
FORBIDDEN_CONFIGS = {"distractors_100m", "mini_distractors"}

KEY_FIELD = "__key__"
IMAGE_FIELD = "jpg"
BBOX_FIELD = "bbox.json"
CLASS_NAME = "object"  # ILIAS has no per-object category name


# ---------------------------------------------------------------- loading

def load_subset(config: str) -> list[dict[str, Any]]:
    """Load one subset, print its schema, check the fields, return its rows."""
    if config in FORBIDDEN_CONFIGS:
        sys.exit(f"Refusing to load the distractor subset '{config}'.")

    print(f"\n=== Loading '{config}' ===")
    data = load_dataset(DATASET_NAME, name=config)
    print(f"[{config}] splits: {list(data.keys())}")

    rows: list[dict[str, Any]] = []
    for split_name, split in data.items():
        print(f"[{config}/{split_name}] rows: {len(split)}")
        print(f"[{config}/{split_name}] features: {split.features}")

        missing = [f for f in (KEY_FIELD, IMAGE_FIELD) if f not in split.column_names]
        if missing:
            sys.exit(
                f"[{config}/{split_name}] missing field(s) {missing}. "
                f"Available columns: {split.column_names}"
            )

        # Keep the original JPEG bytes instead of decoding every image up front.
        if isinstance(split.features[IMAGE_FIELD], HFImage):
            split = split.cast_column(IMAGE_FIELD, HFImage(decode=False))

        rows.extend(split)
    return rows


def object_id_from_key(key: Any, config: str) -> str:
    """'bold_bimp_000/pos/P000_07' -> 'bold_bimp_000'."""
    if not isinstance(key, str) or "/" not in key:
        sys.exit(
            f"[{config}] unexpected {KEY_FIELD} value {key!r}: expected "
            "'<object>/<...>'. Send this printout for help."
        )
    return key.split("/", 1)[0]


def print_example_keys(config: str, rows: list[dict[str, Any]], n: int = 5) -> None:
    print(f"[{config}] example keys:")
    for row in rows[:n]:
        key = row[KEY_FIELD]
        print(f"    {key}  ->  object id: {object_id_from_key(key, config)}")


# ---------------------------------------------------------------- images

def to_pil(value: Any) -> Image.Image | None:
    """Turn an undecoded HF image value (or a PIL image) into an RGB PIL image."""
    if value is None:
        return None
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, dict) and value.get("bytes"):
        image = Image.open(io.BytesIO(value["bytes"]))
    elif isinstance(value, dict) and value.get("path"):
        image = Image.open(value["path"])
    elif isinstance(value, (bytes, bytearray)):
        image = Image.open(io.BytesIO(value))
    else:
        return None
    return image.convert("RGB")


def save_rgb_jpeg(value: Any, path: Path) -> bool:
    image = to_pil(value)
    if image is None:
        return False
    image.save(path, format="JPEG", quality=95)  # original size, no resize or crop
    return True


def parse_bboxes(value: Any) -> list[list[float]]:
    if value is None:
        return []
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if not isinstance(value, list):
        return []
    if len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
        value = [value]  # a single box
    return [b for b in value if isinstance(b, list) and len(b) == 4]


# ---------------------------------------------------------------- output

def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def folder_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num_objects", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, default=Path("data/ex1_data"))
    parser.add_argument("--inspect_only", action="store_true",
                        help="print schema and example keys, then stop")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow writing into a non-empty output folder")
    args = parser.parse_args()

    query_rows = load_subset(QUERY_CONFIG)
    gallery_rows = load_subset(GALLERY_CONFIG)

    print()
    print_example_keys(QUERY_CONFIG, query_rows)
    print_example_keys(GALLERY_CONFIG, gallery_rows)

    # Group rows by object id.
    queries_by_obj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in query_rows:
        queries_by_obj[object_id_from_key(row[KEY_FIELD], QUERY_CONFIG)].append(row)
    gallery_by_obj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in gallery_rows:
        gallery_by_obj[object_id_from_key(row[KEY_FIELD], GALLERY_CONFIG)].append(row)

    eligible = sorted(set(queries_by_obj) & set(gallery_by_obj))
    print(f"\nObjects with queries: {len(queries_by_obj)}, with positives: "
          f"{len(gallery_by_obj)}, with both: {len(eligible)}")
    if not eligible:
        sys.exit("No object ids match between queries and positives. "
                 "The key convention is different from expected: send this printout.")

    if args.inspect_only:
        print("\n--inspect_only set: nothing written.")
        return

    n = min(args.num_objects, len(eligible))
    if n < args.num_objects:
        print(f"Only {len(eligible)} usable objects: using all of them.")
    selected = sorted(random.Random(args.seed).sample(eligible, n))
    short_ids = {orig: f"obj{i:03d}" for i, orig in enumerate(selected, start=1)}

    out = args.output_dir
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        sys.exit(f"{out} is not empty. Use --overwrite or choose another --output_dir.")
    (out / "queries").mkdir(parents=True, exist_ok=True)
    (out / "gallery").mkdir(parents=True, exist_ok=True)

    query_csv, label_csv, bbox_csv, skipped = [], [], [], 0
    for orig in selected:
        sid = short_ids[orig]

        # One query per object: the first one that has image data.
        query_name = f"{sid}.jpg"
        if not any(save_rgb_jpeg(r[IMAGE_FIELD], out / "queries" / query_name)
                   for r in queries_by_obj[orig]):
            print(f"  warning: no usable query image for {orig}; skipping object")
            continue
        query_csv.append({"object_id": sid, "query_image": query_name,
                          "class_name": CLASS_NAME})

        n_saved = 0
        for row in gallery_by_obj[orig]:
            name = f"{sid}_{n_saved + 1}.jpg"
            if not save_rgb_jpeg(row[IMAGE_FIELD], out / "gallery" / name):
                skipped += 1  # e.g. rows with only a download URL
                continue
            n_saved += 1
            label_csv.append({"image": name, "object_id": sid})
            for x, y, w, h in parse_bboxes(row.get(BBOX_FIELD)):
                bbox_csv.append({"image": name, "x": x, "y": y, "w": w, "h": h})

    write_csv(out / "queries.csv", ["object_id", "query_image", "class_name"], query_csv)
    write_csv(out / "labels.csv", ["image", "object_id"], label_csv)
    write_csv(out / "id_map.csv", ["object_id", "original_ilias_id"],
              [{"object_id": short_ids[o], "original_ilias_id": o} for o in selected])
    write_csv(out / "bboxes.csv", ["image", "x", "y", "w", "h"], bbox_csv)

    print("\n=== Summary ===")
    print(f"Objects:          {len(query_csv)}")
    print(f"Query images:     {len(query_csv)}")
    print(f"Gallery images:   {len(label_csv)}")
    if query_csv:
        print(f"Gallery / object: {len(label_csv) / len(query_csv):.1f}")
    if skipped:
        print(f"Skipped rows without image data: {skipped}")
    print(f"Size on disk:     {folder_size_mb(out):.1f} MB  ({out.resolve()})")


if __name__ == "__main__":
    main()