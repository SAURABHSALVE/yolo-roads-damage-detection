"""
Script 4: Data Quality Validator
Validates dataset integrity — checks for orphan images, missing files,
corrupt annotations, bbox sanity, and duplicate entries.

This is the kind of data quality gate a data engineer builds before
any model training pipeline runs.

Usage: python data_validator.py
"""

import json
import os
import sys
from collections import Counter, defaultdict


class ValidationReport:
    """Collects pass/fail/warn results for a structured quality report."""

    def __init__(self):
        self.checks = []

    def add(self, name, status, detail=""):
        self.checks.append({"name": name, "status": status, "detail": detail})

    def passed(self, name, detail=""):
        self.add(name, "PASS", detail)

    def failed(self, name, detail=""):
        self.add(name, "FAIL", detail)

    def warned(self, name, detail=""):
        self.add(name, "WARN", detail)

    def print_report(self):
        print(f"\n{'='*65}")
        print(f"  DATA VALIDATION REPORT")
        print(f"{'='*65}\n")

        for check in self.checks:
            icon = {"PASS": "[PASS]", "FAIL": "[FAIL]", "WARN": "[WARN]"}[check["status"]]
            print(f"  {icon}  {check['name']}")
            if check["detail"]:
                for line in check["detail"].split("\n"):
                    print(f"           {line}")

        total = len(self.checks)
        passed = sum(1 for c in self.checks if c["status"] == "PASS")
        failed = sum(1 for c in self.checks if c["status"] == "FAIL")
        warned = sum(1 for c in self.checks if c["status"] == "WARN")

        print(f"\n{'='*65}")
        print(f"  SUMMARY: {passed}/{total} passed, {warned} warnings, {failed} failures")
        print(f"{'='*65}\n")

        return failed == 0


def load_coco(path):
    with open(path, "r") as f:
        return json.load(f)


def validate_schema(data, report, split):
    """Check that COCO JSON has required top-level keys."""
    required = ["images", "annotations", "categories"]
    missing = [k for k in required if k not in data]
    if missing:
        report.failed(f"[{split}] Schema check", f"Missing keys: {missing}")
    else:
        report.passed(f"[{split}] Schema check", f"Keys present: {list(data.keys())}")


def validate_categories(data, report, split):
    """Check categories are well-formed."""
    cats = data.get("categories", [])
    if not cats:
        report.warned(f"[{split}] Categories", "No categories defined")
        return

    ids = [c["id"] for c in cats]
    names = [c["name"] for c in cats]

    if len(ids) != len(set(ids)):
        report.failed(f"[{split}] Category IDs", "Duplicate category IDs found")
    else:
        report.passed(f"[{split}] Category IDs unique", f"{len(ids)} categories: {names}")


def validate_images(data, img_dir, report, split):
    """Cross-check JSON image entries against actual files on disk."""
    json_files = {img["file_name"] for img in data["images"]}
    disk_files = set(os.listdir(img_dir)) if os.path.isdir(img_dir) else set()

    # Images in JSON but missing from disk
    missing_on_disk = json_files - disk_files
    if missing_on_disk:
        report.failed(
            f"[{split}] Missing image files",
            f"{len(missing_on_disk)} images in JSON but not on disk\n"
            f"Examples: {list(missing_on_disk)[:3]}"
        )
    else:
        report.passed(f"[{split}] All JSON images exist on disk", f"{len(json_files)} images verified")

    # Images on disk but not in JSON (orphans)
    orphans = disk_files - json_files
    img_orphans = {f for f in orphans if f.lower().endswith((".jpg", ".jpeg", ".png"))}
    if img_orphans:
        report.warned(
            f"[{split}] Orphan images (on disk, not in JSON)",
            f"{len(img_orphans)} image files have no annotations\n"
            f"Examples: {list(img_orphans)[:3]}"
        )
    else:
        report.passed(f"[{split}] No orphan images", "All disk images are in JSON")


def validate_annotations(data, report, split):
    """Validate annotation integrity: IDs, references, bbox sanity."""
    images = data["images"]
    annotations = data["annotations"]
    categories = {c["id"]: c["name"] for c in data["categories"]}

    if not annotations:
        report.warned(f"[{split}] Annotations", "No annotations present")
        return

    img_lookup = {img["id"]: img for img in images}
    valid_cat_ids = set(categories.keys())

    # Check for duplicate annotation IDs
    ann_ids = [a["id"] for a in annotations]
    dupes = [aid for aid, count in Counter(ann_ids).items() if count > 1]
    if dupes:
        report.failed(f"[{split}] Duplicate annotation IDs", f"{len(dupes)} duplicates: {dupes[:5]}")
    else:
        report.passed(f"[{split}] Annotation IDs unique", f"{len(ann_ids)} annotations")

    # Check annotation references
    bad_img_refs = []
    bad_cat_refs = []
    bad_bboxes = []
    zero_area = []
    out_of_bounds = []

    for ann in annotations:
        # Image reference
        if ann["image_id"] not in img_lookup:
            bad_img_refs.append(ann["id"])
            continue

        # Category reference
        if ann["category_id"] not in valid_cat_ids:
            bad_cat_refs.append(ann["id"])

        # Bbox validation
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            bad_bboxes.append(ann["id"])
            continue

        x, y, w, h = bbox
        img = img_lookup[ann["image_id"]]

        if w <= 0 or h <= 0:
            zero_area.append(ann["id"])

        if x < 0 or y < 0 or (x + w) > img["width"] + 1 or (y + h) > img["height"] + 1:
            out_of_bounds.append(ann["id"])

    # Report results
    if bad_img_refs:
        report.failed(f"[{split}] Invalid image references", f"{len(bad_img_refs)} annotations reference non-existent images")
    else:
        report.passed(f"[{split}] Image references valid")

    if bad_cat_refs:
        report.failed(f"[{split}] Invalid category references", f"{len(bad_cat_refs)} annotations reference unknown categories")
    else:
        report.passed(f"[{split}] Category references valid")

    if bad_bboxes:
        report.failed(f"[{split}] Malformed bboxes", f"{len(bad_bboxes)} annotations have invalid bbox format")
    else:
        report.passed(f"[{split}] Bbox format valid", "All bboxes have 4 values")

    if zero_area:
        report.failed(f"[{split}] Zero-area bboxes", f"{len(zero_area)} bboxes have width or height <= 0")
    else:
        report.passed(f"[{split}] Bbox dimensions valid", "All bboxes have positive width/height")

    if out_of_bounds:
        report.warned(f"[{split}] Out-of-bounds bboxes", f"{len(out_of_bounds)} bboxes extend beyond image dimensions")
    else:
        report.passed(f"[{split}] Bboxes within image bounds")


def validate_duplicates(data, report, split):
    """Check for duplicate images (by filename)."""
    filenames = [img["file_name"] for img in data["images"]]
    dupes = [fn for fn, count in Counter(filenames).items() if count > 1]
    if dupes:
        report.failed(f"[{split}] Duplicate image filenames", f"{len(dupes)} duplicates: {dupes[:3]}")
    else:
        report.passed(f"[{split}] No duplicate filenames", f"{len(filenames)} unique images")


def validate_class_balance(data, report, split):
    """Warn about severe class imbalance."""
    annotations = data["annotations"]
    categories = {c["id"]: c["name"] for c in data["categories"]}
    if not annotations or len(categories) < 2:
        return

    cat_counts = Counter(a["category_id"] for a in annotations)
    counts = list(cat_counts.values())
    ratio = max(counts) / min(counts) if min(counts) > 0 else float("inf")

    detail = ", ".join(f"{categories[cid]}: {cnt}" for cid, cnt in cat_counts.most_common())
    if ratio > 3:
        report.warned(f"[{split}] Class imbalance (ratio {ratio:.1f}:1)", detail)
    else:
        report.passed(f"[{split}] Class balance acceptable", detail)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    report = ValidationReport()

    for split in ["train", "val"]:
        json_path = os.path.join(base_dir, f"{split}.json")
        img_dir = os.path.join(base_dir, split)

        if not os.path.exists(json_path):
            report.warned(f"[{split}] JSON file", f"{json_path} not found")
            continue

        data = load_coco(json_path)

        validate_schema(data, report, split)
        validate_categories(data, report, split)
        validate_images(data, img_dir, report, split)
        validate_annotations(data, report, split)
        validate_duplicates(data, report, split)
        validate_class_balance(data, report, split)

    all_passed = report.print_report()
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
