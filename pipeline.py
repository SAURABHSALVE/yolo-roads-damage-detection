"""
Script 7: Data Pipeline Orchestrator
Runs the full data engineering pipeline end-to-end with logging.
This is what a data engineer builds to make the workflow reproducible.

Pipeline steps:
  1. Validate data quality
  2. Split train/val
  3. Generate EDA report
  4. Convert COCO -> YOLO
  5. Final summary

Usage: python pipeline.py [--val_ratio 0.2] [--seed 42]
"""

import json
import os
import sys
import time
import logging
import argparse
import subprocess


def setup_logging(log_dir):
    """Configure logging to both file and console."""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"pipeline_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return log_file


def run_step(step_num, name, command, base_dir):
    """Run a pipeline step as a subprocess and capture output."""
    logging.info(f"")
    logging.info(f"{'='*55}")
    logging.info(f"  STEP {step_num}: {name}")
    logging.info(f"{'='*55}")

    start = time.time()
    result = subprocess.run(
        command,
        cwd=base_dir,
        capture_output=True,
        text=True,
    )
    elapsed = time.time() - start

    # Log output
    if result.stdout:
        for line in result.stdout.strip().split("\n"):
            logging.info(f"  {line}")

    if result.returncode != 0:
        logging.error(f"  Step {step_num} FAILED (exit code {result.returncode})")
        if result.stderr:
            for line in result.stderr.strip().split("\n"):
                logging.error(f"  {line}")
        return False, elapsed

    logging.info(f"  Completed in {elapsed:.1f}s")
    return True, elapsed


def main():
    parser = argparse.ArgumentParser(description="Run full data engineering pipeline")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Val split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--skip_split", action="store_true", help="Skip train/val split")
    parser.add_argument("--skip_eda", action="store_true", help="Skip EDA report")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    python = sys.executable
    log_file = setup_logging(os.path.join(base_dir, "logs"))

    logging.info(f"Road Damage Detection - Data Pipeline")
    logging.info(f"Log file: {log_file}")
    logging.info(f"Python: {python}")
    logging.info(f"Working dir: {base_dir}")

    steps = []
    total_start = time.time()

    # Step 1: Validate
    ok, t = run_step(1, "DATA VALIDATION", [python, "data_validator.py"], base_dir)
    steps.append(("Data Validation", ok, t))
    if not ok:
        logging.warning("  Validation had failures - continuing anyway (check warnings)")

    # Step 2: Train/Val split
    if not args.skip_split:
        ok, t = run_step(2, "TRAIN/VAL SPLIT",
            [python, "train_val_split.py",
             "--val_ratio", str(args.val_ratio),
             "--seed", str(args.seed)],
            base_dir)
        steps.append(("Train/Val Split", ok, t))
    else:
        logging.info("  Skipping train/val split (--skip_split)")
        steps.append(("Train/Val Split", None, 0))

    # Step 3: EDA Report
    if not args.skip_eda:
        ok, t = run_step(3, "EDA REPORT", [python, "eda_report.py"], base_dir)
        steps.append(("EDA Report", ok, t))
    else:
        logging.info("  Skipping EDA report (--skip_eda)")
        steps.append(("EDA Report", None, 0))

    # Step 4: COCO -> YOLO conversion
    ok, t = run_step(4, "COCO -> YOLO CONVERSION",
        [python, "coco_to_yolo.py", "--output", "yolo_dataset"],
        base_dir)
    steps.append(("COCO -> YOLO", ok, t))

    # Step 5: Final validation on converted data
    ok, t = run_step(5, "POST-CONVERSION VALIDATION", [python, "data_validator.py"], base_dir)
    steps.append(("Post Validation", ok, t))

    # Summary
    total_time = time.time() - total_start
    logging.info(f"")
    logging.info(f"{'='*55}")
    logging.info(f"  PIPELINE SUMMARY")
    logging.info(f"{'='*55}")
    logging.info(f"")
    logging.info(f"  {'Step':<25s} {'Status':<10s} {'Time':>8s}")
    logging.info(f"  {'-'*25} {'-'*10} {'-'*8}")

    for name, ok, t in steps:
        if ok is None:
            status = "SKIPPED"
        elif ok:
            status = "OK"
        else:
            status = "FAILED"
        logging.info(f"  {name:<25s} {status:<10s} {t:>7.1f}s")

    logging.info(f"")
    logging.info(f"  Total pipeline time: {total_time:.1f}s")
    logging.info(f"  Log saved to: {log_file}")

    failed = sum(1 for _, ok, _ in steps if ok is False)
    if failed:
        logging.warning(f"  {failed} step(s) had issues - review logs above")
    else:
        logging.info(f"  All steps completed successfully!")


if __name__ == "__main__":
    main()
