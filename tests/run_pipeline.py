#!/usr/bin/env python3
"""
Run the full circle-detection pipeline on images in tests/test_images.

This script prints a step-by-step trace so you can follow the pipeline end to end.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circle_detector import CircleDetector, load_config  # noqa: E402


def iter_images(folder: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])


def print_candidate_trace(index: int, trace: dict) -> None:
    print(f"  Candidate {index + 1}: color_hint={trace['color_hint']} bbox={trace['bbox']} area={trace['area']:.1f}")
    for step in trace.get("geometry", []):
        if step.get("skipped"):
            print(f"    Geometry {step['method']}: skipped")
            continue
        success = step.get("success", False)
        conf = step.get("confidence")
        meta = step.get("meta")
        if conf is None:
            print(f"    Geometry {step['method']}: success={success}")
        else:
            print(f"    Geometry {step['method']}: success={success} confidence={conf:.3f}")
        if meta:
            print(f"      meta: {meta}")
    color_confirm = trace.get("color_confirm")
    if color_confirm:
        print(f"    Color confirm: confirmed={color_confirm['confirmed']} color={color_confirm['color']} score={color_confirm['score']:.3f}")
    print(f"    Decision: {trace.get('decision')}")


def run_pipeline(images_dir: Path, config_path: str | None) -> None:
    if not images_dir.exists():
        print(f"Images folder not found: {images_dir}")
        return

    images = iter_images(images_dir)
    if not images:
        print(f"No images found in: {images_dir}")
        return

    config = load_config(config_path)
    detector = CircleDetector(config)

    for image_path in images:
        print("=" * 80)
        print(f"Image: {image_path.name}")

        image = cv2.imread(str(image_path))
        if image is None:
            print("  Failed to load image.")
            continue

        detections, trace = detector.detect_with_trace(image)

        print(f"  Preprocess: shape={trace['preprocess'].get('shape')} blur={trace['preprocess'].get('blur_type')} clahe={trace['preprocess'].get('use_clahe')}")
        print("  Masks (nonzero pixels):")
        for color, count in trace.get("masks", {}).items():
            print(f"    {color}: {count}")

        print(f"  Candidates: {len(trace.get('candidates', []))}")
        for idx, cand in enumerate(trace.get("candidates", [])):
            print_candidate_trace(idx, cand)

        print("  Detections before dedupe:")
        print(json.dumps(trace.get("detections_before_dedupe", []), indent=2))

        print("  Detections after dedupe:")
        print(json.dumps(trace.get("detections", []), indent=2))

        print("  Timings (ms):")
        for stage, duration in trace.get("timings", {}).items():
            print(f"    {stage}: {duration * 1000:.2f}")

        print(f"  Final count: {len(detections)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full circle detector pipeline on test images")
    parser.add_argument(
        "--images",
        default=str(ROOT / "tests" / "test_images"),
        help="Path to test images folder",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config YAML (optional)",
    )

    args = parser.parse_args()
    run_pipeline(Path(args.images), args.config)


if __name__ == "__main__":
    main()
