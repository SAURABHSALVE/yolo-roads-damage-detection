"""
Script 5: Train/Val Splitter
Splits the COCO training set into train + val (stratified by category).
Generates new train.json and val.json without moving any image files.

This solves the real problem: val.json is empty, so there's no validation set.

Usage: python train_val_split.py [--val_ratio 0.2] [--seed 42]
"""

import json
import os
import random
import argparse
from collections import defaultdict, Counter


def load_coco(path):
    with open(path, "r") as f:
        return json.load(f)


def stratified_split(images, annotations, val_ratio, seed):
    """
    Split images into train/val, stratified by the dominant category
    in each image's annotations. This ensures both splits have similar
    class distributions.
    """
    random.seed(seed)

    # Map image_id -> list of annotations
    img_anns = defaultdict(list)
    for ann in annotations:
        img_anns[ann["image_id"]].append(ann)

    # Assign each image to a "stratify group" based on its dominant category
    # Images with no annotations go into a special group
    groups = defaultdict(list)
    for img in images:
        anns = img_anns.get(img["id"], [])
        if not anns:
            groups["no_annotation"].append(img)
        else:
            cat_counts = Counter(a["category_id"] for a in anns)
            dominant_cat = cat_counts.most_common(1)[0][0]
            groups[dominant_cat].append(img)

    train_imgs = []
    val_imgs = []

    for group_key, group_images in groups.items():
        random.shuffle(group_images)
        n_val = max(1, int(len(group_images) * val_ratio))
        val_imgs.extend(group_images[:n_val])
        train_imgs.extend(group_images[n_val:])

    return train_imgs, val_imgs


def build_coco_json(images, annotations, categories, original_data):
    """Build a valid COCO JSON dict for a subset of images."""
    img_ids = {img["id"] for img in images}
    subset_anns = [a for a in annotations if a["image_id"] in img_ids]

    return {
        "images": images,
        "annotations": subset_anns,
        "categories": categories,
        "type": original_data.get("type", "instances"),
        "info": original_data.get("info", {}),
        "licenses": original_data.get("licenses", []),
    }


def main():
    parser = argparse.ArgumentParser(description="Split COCO dataset into train/val")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Fraction for validation (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default=None, help="Output dir (default: same as input)")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(base_dir, "train.json")
    output_dir = args.output_dir or base_dir

    print(f"Loading {input_path}...")
    data = load_coco(input_path)

    images = data["images"]
    annotations = data["annotations"]
    categories = data["categories"]
    cat_names = {c["id"]: c["name"] for c in categories}

    print(f"  Total images: {len(images)}, annotations: {len(annotations)}")

    # Perform stratified split
    train_imgs, val_imgs = stratified_split(images, annotations, args.val_ratio, args.seed)

    train_json = build_coco_json(train_imgs, annotations, categories, data)
    val_json = build_coco_json(val_imgs, annotations, categories, data)

    # Save
    train_out = os.path.join(output_dir, "train.json")
    val_out = os.path.join(output_dir, "val.json")

    # Backup originals
    backup_path = os.path.join(output_dir, "train_original_backup.json")
    if not os.path.exists(backup_path):
        print(f"\n  Backing up original train.json -> train_original_backup.json")
        with open(input_path, "r") as f:
            original = f.read()
        with open(backup_path, "w") as f:
            f.write(original)

    with open(train_out, "w") as f:
        json.dump(train_json, f)
    with open(val_out, "w") as f:
        json.dump(val_json, f)

    # Report
    print(f"\n{'='*55}")
    print(f"  SPLIT RESULTS (val_ratio={args.val_ratio}, seed={args.seed})")
    print(f"{'='*55}")
    print(f"\n  {'':>12s} {'Train':>8s} {'Val':>8s} {'Total':>8s}")
    print(f"  {'Images':>12s} {len(train_json['images']):>8d} {len(val_json['images']):>8d} {len(images):>8d}")
    print(f"  {'Annotations':>12s} {len(train_json['annotations']):>8d} {len(val_json['annotations']):>8d} {len(annotations):>8d}")

    # Per-category breakdown
    print(f"\n  Per-category annotation counts:")
    for cid, cname in cat_names.items():
        t_count = sum(1 for a in train_json["annotations"] if a["category_id"] == cid)
        v_count = sum(1 for a in val_json["annotations"] if a["category_id"] == cid)
        print(f"    {cname:>10s}:  train={t_count:>5d}  val={v_count:>5d}")

    print(f"\n  Saved: {train_out}")
    print(f"  Saved: {val_out}")
    print(f"\n  NOTE: Images stay in the 'train/' folder. Both splits reference")
    print(f"  the same image directory. No files were moved or copied.")


if __name__ == "__main__":
    main()
