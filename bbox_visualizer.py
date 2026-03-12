"""
Script 2: Bounding Box Visualizer
Draws COCO annotations on images and saves the results.
Usage: python bbox_visualizer.py [--num 5] [--split train]
"""

import json
import os
import random
import argparse
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont


# Color per category (RGB)
CATEGORY_COLORS = {
    1: (255, 50, 50),    # Pothole - Red
    2: (50, 150, 255),   # Net - Blue
}

DEFAULT_COLOR = (0, 255, 0)


def load_coco(json_path):
    with open(json_path, "r") as f:
        return json.load(f)


def draw_boxes(image_path, annotations, categories, output_path):
    """Draw bounding boxes on an image and save it."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Try to use a reasonable font size
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except (OSError, IOError):
        font = ImageFont.load_default()

    for ann in annotations:
        x, y, w, h = ann["bbox"]
        cat_id = ann["category_id"]
        cat_name = categories.get(cat_id, f"id={cat_id}")
        color = CATEGORY_COLORS.get(cat_id, DEFAULT_COLOR)

        # Draw rectangle (3px border)
        for offset in range(3):
            draw.rectangle(
                [x - offset, y - offset, x + w + offset, y + h + offset],
                outline=color,
            )

        # Draw label background
        label = f"{cat_name}"
        bbox_text = draw.textbbox((x, y - 22), label, font=font)
        draw.rectangle(bbox_text, fill=color)
        draw.text((x, y - 22), label, fill=(255, 255, 255), font=font)

    img.save(output_path)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Visualize COCO bounding boxes on images")
    parser.add_argument("--num", type=int, default=5, help="Number of images to visualize")
    parser.add_argument("--split", type=str, default="train", help="Dataset split (train/val)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, f"{args.split}.json")
    img_dir = os.path.join(base_dir, args.split)
    output_dir = os.path.join(base_dir, "visualizations")
    os.makedirs(output_dir, exist_ok=True)

    data = load_coco(json_path)
    categories = {c["id"]: c["name"] for c in data["categories"]}

    # Build image_id -> annotations mapping
    img_anns = defaultdict(list)
    for ann in data["annotations"]:
        img_anns[ann["image_id"]].append(ann)

    # Pick images that actually have annotations
    images_with_anns = [img for img in data["images"] if img["id"] in img_anns]

    if not images_with_anns:
        print("No annotated images found!")
        return

    random.seed(args.seed)
    selected = random.sample(images_with_anns, min(args.num, len(images_with_anns)))

    print(f"Drawing boxes on {len(selected)} images from '{args.split}' split...\n")

    for img_info in selected:
        img_path = os.path.join(img_dir, img_info["file_name"])
        if not os.path.exists(img_path):
            print(f"  SKIP (not found): {img_info['file_name']}")
            continue

        anns = img_anns[img_info["id"]]
        out_name = f"viz_{img_info['file_name']}"
        out_path = os.path.join(output_dir, out_name)

        draw_boxes(img_path, anns, categories, out_path)

        cat_summary = ", ".join(
            f"{categories[a['category_id']]}" for a in anns
        )
        print(f"  Saved: {out_name}  ({len(anns)} boxes: {cat_summary})")

    print(f"\nAll visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
