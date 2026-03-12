"""
Script 6: EDA Report Generator
Generates visual charts (saved as PNGs) for exploratory data analysis.
Produces publication-ready plots a data engineer would include in a pipeline report.

Usage: python eda_report.py
Output: reports/ folder with PNG charts
"""

import json
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def load_coco(path):
    with open(path, "r") as f:
        return json.load(f)


def plot_category_distribution(annotations, categories, output_dir):
    """Bar chart of annotation counts per category."""
    cat_counts = Counter(a["category_id"] for a in annotations)
    names = [categories[cid] for cid in sorted(cat_counts.keys())]
    counts = [cat_counts[cid] for cid in sorted(cat_counts.keys())]
    colors = ["#e74c3c", "#3498db"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, counts, color=colors[:len(names)], edgecolor="black", linewidth=0.5)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                str(count), ha="center", va="bottom", fontweight="bold", fontsize=12)

    ax.set_title("Annotation Count by Category", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_xlabel("Damage Type")
    plt.tight_layout()
    path = os.path.join(output_dir, "01_category_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_annotations_per_image(annotations, output_dir):
    """Histogram of how many annotations each image has."""
    anns_per_img = Counter(a["image_id"] for a in annotations)
    counts = list(anns_per_img.values())

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = range(0, max(counts) + 2)
    ax.hist(counts, bins=bins, color="#2ecc71", edgecolor="black", linewidth=0.5, align="left")
    ax.set_title("Annotations Per Image Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Annotations")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(range(0, max(counts) + 1))
    plt.tight_layout()
    path = os.path.join(output_dir, "02_annotations_per_image.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_bbox_size_scatter(annotations, categories, output_dir):
    """Scatter plot of bbox width vs height, colored by category."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {1: "#e74c3c", 2: "#3498db"}

    for cid in sorted(categories.keys()):
        bboxes = [a["bbox"] for a in annotations if a["category_id"] == cid]
        if not bboxes:
            continue
        widths = [b[2] for b in bboxes]
        heights = [b[3] for b in bboxes]
        ax.scatter(widths, heights, alpha=0.4, s=15,
                   color=colors.get(cid, "#999"), label=categories[cid])

    ax.set_title("Bounding Box Dimensions by Category", fontsize=14, fontweight="bold")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, "03_bbox_size_scatter.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_bbox_area_histogram(annotations, categories, output_dir):
    """Histogram of bbox areas per category (log scale)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {1: "#e74c3c", 2: "#3498db"}

    for cid in sorted(categories.keys()):
        areas = [a["bbox"][2] * a["bbox"][3] for a in annotations if a["category_id"] == cid]
        if not areas:
            continue
        ax.hist(areas, bins=50, alpha=0.6, color=colors.get(cid, "#999"),
                label=categories[cid], edgecolor="black", linewidth=0.3)

    ax.set_title("Bounding Box Area Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Area (px^2)")
    ax.set_ylabel("Count")
    ax.set_xscale("log")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, "04_bbox_area_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_spatial_heatmap(annotations, img_w, img_h, output_dir):
    """Heatmap of bbox center positions — shows where damage appears in frames."""
    fig, ax = plt.subplots(figsize=(10, 6))

    grid_h, grid_w = 20, 30
    heatmap = np.zeros((grid_h, grid_w))

    for ann in annotations:
        x, y, w, h = ann["bbox"]
        cx = (x + w / 2) / img_w
        cy = (y + h / 2) / img_h
        gi = min(int(cy * grid_h), grid_h - 1)
        gj = min(int(cx * grid_w), grid_w - 1)
        heatmap[gi][gj] += 1

    im = ax.imshow(heatmap, cmap="YlOrRd", aspect="auto",
                   extent=[0, img_w, img_h, 0])
    plt.colorbar(im, ax=ax, label="Annotation Count")
    ax.set_title("Spatial Heatmap of Damage Locations", fontsize=14, fontweight="bold")
    ax.set_xlabel("Image X (px)")
    ax.set_ylabel("Image Y (px)")
    plt.tight_layout()
    path = os.path.join(output_dir, "05_spatial_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_aspect_ratio(annotations, categories, output_dir):
    """Box plot of aspect ratios (width/height) per category."""
    fig, ax = plt.subplots(figsize=(8, 5))

    data = []
    labels = []
    for cid in sorted(categories.keys()):
        ratios = [a["bbox"][2] / max(a["bbox"][3], 1) for a in annotations if a["category_id"] == cid]
        if ratios:
            data.append(ratios)
            labels.append(categories[cid])

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    colors = ["#e74c3c", "#3498db"]
    for patch, color in zip(bp["boxes"], colors[:len(data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_title("Bbox Aspect Ratio by Category", fontsize=14, fontweight="bold")
    ax.set_ylabel("Aspect Ratio (width / height)")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="Square (1:1)")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, "06_aspect_ratio_boxplot.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "reports")
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(base_dir, "train.json")
    data = load_coco(json_path)

    annotations = data["annotations"]
    categories = {c["id"]: c["name"] for c in data["categories"]}

    if not annotations:
        print("No annotations found. Nothing to plot.")
        return

    # Get image dimensions (assumed uniform)
    img_w = data["images"][0]["width"]
    img_h = data["images"][0]["height"]

    print(f"Generating EDA report ({len(annotations)} annotations, {len(data['images'])} images)...\n")

    plot_category_distribution(annotations, categories, output_dir)
    plot_annotations_per_image(annotations, output_dir)
    plot_bbox_size_scatter(annotations, categories, output_dir)
    plot_bbox_area_histogram(annotations, categories, output_dir)
    plot_spatial_heatmap(annotations, img_w, img_h, output_dir)
    plot_aspect_ratio(annotations, categories, output_dir)

    print(f"\nAll charts saved to: {output_dir}/")


if __name__ == "__main__":
    main()
