"""
Script 3: Annotation Converter (COCO -> YOLO format)
Converts COCO JSON annotations to YOLO .txt format.

YOLO format per line: <class_id> <x_center> <y_center> <width> <height>
All values normalized to [0, 1].
YOLO class IDs are 0-indexed (COCO category 1 -> YOLO class 0, etc.)

NOTE: Images are NOT copied. dataset.yaml points to the original image folders
to save disk space. Only lightweight .txt label files are created.
"""

import json
import os
import argparse
from collections import defaultdict


def coco_bbox_to_yolo(bbox, img_w, img_h):
    """Convert COCO bbox [x, y, w, h] to YOLO [x_center, y_center, w, h] normalized."""
    x, y, w, h = bbox
    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    w_norm = w / img_w
    h_norm = h / img_h
    # Clamp to [0, 1]
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w_norm = max(0.0, min(1.0, w_norm))
    h_norm = max(0.0, min(1.0, h_norm))
    return x_center, y_center, w_norm, h_norm


def convert(json_path, img_dir, output_dir, split_name):
    """Convert a single COCO JSON file to YOLO format."""
    with open(json_path, "r") as f:
        data = json.load(f)

    categories = {c["id"]: c["name"] for c in data["categories"]}
    # Map COCO category IDs to 0-indexed YOLO class IDs
    sorted_cat_ids = sorted(categories.keys())
    coco_to_yolo_cls = {cid: idx for idx, cid in enumerate(sorted_cat_ids)}

    # Group annotations by image
    img_anns = defaultdict(list)
    for ann in data["annotations"]:
        img_anns[ann["image_id"]].append(ann)

    # Only create labels dir (no image copying to save disk space)
    lbl_out = os.path.join(output_dir, "labels", split_name)
    os.makedirs(lbl_out, exist_ok=True)

    converted = 0
    skipped = 0

    for img_info in data["images"]:
        img_id = img_info["id"]
        file_name = img_info["file_name"]
        img_w = img_info["width"]
        img_h = img_info["height"]

        src_img = os.path.join(img_dir, file_name)
        if not os.path.exists(src_img):
            skipped += 1
            continue

        # Write YOLO label file
        label_name = os.path.splitext(file_name)[0] + ".txt"
        label_path = os.path.join(lbl_out, label_name)

        anns = img_anns.get(img_id, [])
        with open(label_path, "w") as lf:
            for ann in anns:
                cls_id = coco_to_yolo_cls[ann["category_id"]]
                xc, yc, wn, hn = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
                lf.write(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")

        converted += 1

    return converted, skipped, coco_to_yolo_cls, categories


def write_dataset_yaml(output_dir, base_dir, coco_to_yolo_cls, categories):
    """Write a dataset.yaml for YOLO training."""
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    names = [categories[cid] for cid in sorted(coco_to_yolo_cls.keys())]

    # Point to original image folders (no copies)
    train_img = os.path.abspath(os.path.join(base_dir, "train"))
    val_img = os.path.abspath(os.path.join(base_dir, "val"))

    with open(yaml_path, "w") as f:
        f.write(f"# Road Damage Detection - YOLO Dataset Config\n")
        f.write(f"# Images are referenced from original folders (not copied)\n\n")
        f.write(f"path: {os.path.abspath(output_dir)}\n")
        f.write(f"train: {train_img}\n")
        f.write(f"val: {val_img}\n\n")
        f.write(f"nc: {len(names)}\n")
        f.write(f"names: {names}\n")

    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Convert COCO annotations to YOLO format")
    parser.add_argument("--output", type=str, default="yolo_dataset", help="Output directory name")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, args.output)

    print("Converting COCO -> YOLO format...\n")
    print("  (Only creating label files - images stay in place to save disk space)\n")

    all_cls = None
    all_cats = None

    for split in ["train", "val"]:
        json_path = os.path.join(base_dir, f"{split}.json")
        img_dir = os.path.join(base_dir, split)

        if not os.path.exists(json_path):
            print(f"  Skipping {split}: {json_path} not found")
            continue

        converted, skipped, coco_to_yolo_cls, categories = convert(
            json_path, img_dir, output_dir, split
        )
        all_cls = coco_to_yolo_cls
        all_cats = categories

        print(f"  [{split}] Converted: {converted} labels, Skipped: {skipped}")

    # Write dataset.yaml
    if all_cls and all_cats:
        yaml_path = write_dataset_yaml(output_dir, base_dir, all_cls, all_cats)
        print(f"\n  Class mapping (COCO -> YOLO):")
        for cid, yid in all_cls.items():
            print(f"    {all_cats[cid]} (coco_id={cid}) -> yolo_class={yid}")
        print(f"\n  dataset.yaml: {yaml_path}")

    print(f"\nDone! Output structure:")
    print(f"  {output_dir}/labels/train/  (.txt label files)")
    print(f"  {output_dir}/labels/val/")
    print(f"  {output_dir}/dataset.yaml")
    print(f"\n  Images referenced from: {os.path.join(base_dir, 'train/')}")


if __name__ == "__main__":
    main()
