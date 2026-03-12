"""
Script 1: Dataset Analyzer
Analyzes the COCO-format road damage detection dataset.
Outputs stats on images, annotations, category distribution, bbox sizes, etc.
"""

import json
import os
from collections import Counter, defaultdict


def load_coco(json_path):
    with open(json_path, "r") as f:
        return json.load(f)


def analyze(data, split_name):
    images = data["images"]
    annotations = data["annotations"]
    categories = {c["id"]: c["name"] for c in data["categories"]}

    print(f"\n{'='*60}")
    print(f"  {split_name.upper()} SPLIT ANALYSIS")
    print(f"{'='*60}")

    # Basic counts
    print(f"\nImages:       {len(images)}")
    print(f"Annotations:  {len(annotations)}")
    print(f"Categories:   {categories}")

    if not annotations:
        print("  (No annotations to analyze)")
        return

    # Category distribution
    cat_counts = Counter(a["category_id"] for a in annotations)
    print(f"\n--- Category Distribution ---")
    for cid, count in cat_counts.most_common():
        pct = count / len(annotations) * 100
        bar = "#" * int(pct / 2)
        print(f"  {categories[cid]:>10s} (id={cid}): {count:>5d}  ({pct:5.1f}%)  {bar}")

    # Images with/without annotations
    annotated_img_ids = set(a["image_id"] for a in annotations)
    all_img_ids = set(img["id"] for img in images)
    unannotated = all_img_ids - annotated_img_ids
    print(f"\n--- Image Coverage ---")
    print(f"  Images with annotations:    {len(annotated_img_ids)}")
    print(f"  Images without annotations: {len(unannotated)}")

    # Annotations per image
    anns_per_img = Counter(a["image_id"] for a in annotations)
    counts = list(anns_per_img.values())
    print(f"\n--- Annotations Per Image ---")
    print(f"  Min: {min(counts)}   Max: {max(counts)}   Avg: {sum(counts)/len(counts):.2f}")

    # Distribution of annotation counts
    count_dist = Counter(counts)
    print(f"  Distribution:")
    for n in sorted(count_dist):
        print(f"    {n} annotation(s): {count_dist[n]} images")

    # Bounding box size analysis
    print(f"\n--- Bounding Box Size Analysis ---")
    for cid, cname in categories.items():
        bboxes = [a["bbox"] for a in annotations if a["category_id"] == cid]
        if not bboxes:
            continue
        widths = [b[2] for b in bboxes]
        heights = [b[3] for b in bboxes]
        areas = [b[2] * b[3] for b in bboxes]
        print(f"\n  [{cname}] ({len(bboxes)} boxes)")
        print(f"    Width  - min: {min(widths):.0f}  max: {max(widths):.0f}  avg: {sum(widths)/len(widths):.0f}")
        print(f"    Height - min: {min(heights):.0f}  max: {max(heights):.0f}  avg: {sum(heights)/len(heights):.0f}")
        print(f"    Area   - min: {min(areas):.0f}  max: {max(areas):.0f}  avg: {sum(areas)/len(areas):.0f}")

    # Image resolution check
    resolutions = Counter((img["width"], img["height"]) for img in images)
    print(f"\n--- Image Resolutions ---")
    for (w, h), count in resolutions.most_common():
        print(f"  {w}x{h}: {count} images")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    for split in ["train", "val"]:
        json_path = os.path.join(base_dir, f"{split}.json")
        if not os.path.exists(json_path):
            print(f"Skipping {split}: {json_path} not found")
            continue
        data = load_coco(json_path)
        analyze(data, split)

    print(f"\n{'='*60}")
    print("  Analysis complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
