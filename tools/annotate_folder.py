#!/usr/bin/env python3
"""
Batch annotation tool.

Processes a folder of images and saves annotated versions with detection overlays.

Usage:
    python annotate_folder.py --input images/ --output annotated/
    python annotate_folder.py --input images/ --output annotated/ --config config/circle_detector.yaml
"""

import argparse
from pathlib import Path
from typing import Optional

import cv2

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from circle_detector import CircleDetector, load_config, annotate_image


def annotate_folder(
    input_dir: str,
    output_dir: str,
    config_path: Optional[str] = None,
    extensions: tuple = ('.png', '.jpg', '.jpeg', '.bmp')
):
    """
    Process and annotate all images in a folder.
    
    Args:
        input_dir: Input directory path
        output_dir: Output directory path
        config_path: Optional config file path
        extensions: Supported image extensions
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.is_dir():
        raise ValueError(f"Not a directory: {input_dir}")
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find images
    images = []
    for ext in extensions:
        images.extend(input_path.glob(f"*{ext}"))
        images.extend(input_path.glob(f"*{ext.upper()}"))
    
    images = sorted(set(images))
    
    if not images:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(images)} images")
    
    # Load config and create detector
    config = load_config(config_path)
    detector = CircleDetector(config)
    
    total_circles = 0
    
    for i, img_path in enumerate(images):
        print(f"[{i+1}/{len(images)}] Processing: {img_path.name}", end=" ")
        
        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            print("- FAILED to load")
            continue
        
        # Detect circles
        detections = detector.detect(image)
        num_circles = len(detections)
        total_circles += num_circles
        
        # Annotate
        annotated = annotate_image(image, detections)
        
        # Save
        out_file = output_path / f"annotated_{img_path.name}"
        cv2.imwrite(str(out_file), annotated)
        
        print(f"- {num_circles} circles")
    
    print(f"\nDone! Total circles detected: {total_circles}")
    print(f"Annotated images saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Batch annotation tool")
    parser.add_argument("--input", "-i", required=True, help="Input directory")
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument("--config", "-c", help="Path to config YAML")
    
    args = parser.parse_args()
    
    annotate_folder(args.input, args.output, args.config)


if __name__ == "__main__":
    main()
