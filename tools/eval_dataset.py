#!/usr/bin/env python3
"""
Dataset evaluation tool.

Evaluates detector performance on a labeled dataset.
Computes precision, recall, and mean pixel error per color.

Label format:
{
  "image": "img_001.jpg",
  "circles": [
    {"color": "red", "center_px": {"x": 532, "y": 410}},
    {"color": "white", "center_px": {"x": 120, "y": 900}}
  ]
}

Usage:
    python eval_dataset.py --images folder/ --labels labels.json --out metrics.json
"""

import argparse
import json
import math
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from circle_detector import detect_circles, load_config


def load_labels(labels_path: str) -> Dict[str, List[Dict]]:
    """Load labels from JSON file."""
    with open(labels_path, 'r') as f:
        data = json.load(f)
    
    # Handle both list format and dict format
    if isinstance(data, list):
        labels = {}
        for item in data:
            labels[item["image"]] = item["circles"]
        return labels
    else:
        return {item["image"]: item["circles"] for item in data.get("results", data)}


def match_detections(
    predictions: List[Dict],
    labels: List[Dict],
    match_threshold_px: float = 30.0
) -> Tuple[List[Tuple], List[Dict], List[Dict]]:
    """
    Match predictions to labels using nearest neighbor.
    
    Args:
        predictions: List of predicted detections
        labels: List of ground truth labels
        match_threshold_px: Maximum distance for a valid match
        
    Returns:
        Tuple of (matches, unmatched_preds, unmatched_labels)
        Each match is (pred, label, distance)
    """
    matches = []
    unmatched_preds = list(predictions)
    unmatched_labels = list(labels)
    
    # Greedy matching by distance
    while unmatched_preds and unmatched_labels:
        best_dist = float('inf')
        best_pair = None
        
        for pred in unmatched_preds:
            for label in unmatched_labels:
                # Must match color
                if pred["color"] != label["color"]:
                    continue
                
                # Compute distance
                dx = pred["center_px"]["x"] - label["center_px"]["x"]
                dy = pred["center_px"]["y"] - label["center_px"]["y"]
                dist = math.sqrt(dx**2 + dy**2)
                
                if dist < best_dist and dist <= match_threshold_px:
                    best_dist = dist
                    best_pair = (pred, label)
        
        if best_pair is None:
            break
        
        pred, label = best_pair
        matches.append((pred, label, best_dist))
        unmatched_preds.remove(pred)
        unmatched_labels.remove(label)
    
    return matches, unmatched_preds, unmatched_labels


def evaluate_dataset(
    images_dir: str,
    labels_path: str,
    config_path: Optional[str] = None,
    match_threshold_px: float = 30.0
) -> Dict:
    """
    Evaluate detector on dataset.
    
    Args:
        images_dir: Directory containing images
        labels_path: Path to labels JSON
        config_path: Optional path to config YAML
        match_threshold_px: Distance threshold for matching
        
    Returns:
        Metrics dictionary
    """
    images_path = Path(images_dir)
    labels = load_labels(labels_path)
    config = load_config(config_path)
    
    # Metrics accumulators
    per_color = defaultdict(lambda: {
        "tp": 0, "fp": 0, "fn": 0, "errors": []
    })
    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_errors = []
    
    results_per_image = []
    
    for image_name, image_labels in labels.items():
        image_path = images_path / image_name
        
        if not image_path.exists():
            print(f"Warning: Image not found: {image_path}")
            continue
        
        # Load and detect
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Warning: Could not load: {image_path}")
            continue
        
        predictions = detect_circles(image, config)
        
        # Match predictions to labels
        matches, unmatched_preds, unmatched_labels = match_detections(
            predictions, image_labels, match_threshold_px
        )
        
        # Count TP, FP, FN
        tp = len(matches)
        fp = len(unmatched_preds)
        fn = len(unmatched_labels)
        
        total_tp += tp
        total_fp += fp
        total_fn += fn
        
        # Per-color metrics
        for pred, label, dist in matches:
            color = label["color"]
            per_color[color]["tp"] += 1
            per_color[color]["errors"].append(dist)
            all_errors.append(dist)
        
        for pred in unmatched_preds:
            per_color[pred["color"]]["fp"] += 1
        
        for label in unmatched_labels:
            per_color[label["color"]]["fn"] += 1
        
        # Per-image results
        results_per_image.append({
            "image": image_name,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "num_labels": len(image_labels),
            "num_predictions": len(predictions)
        })
        
        print(f"{image_name}: TP={tp}, FP={fp}, FN={fn}")
    
    # Compute aggregate metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    mean_error = np.mean(all_errors) if all_errors else 0
    std_error = np.std(all_errors) if all_errors else 0
    
    # Per-color summary
    per_color_summary = {}
    for color, stats in per_color.items():
        color_precision = stats["tp"] / (stats["tp"] + stats["fp"]) if (stats["tp"] + stats["fp"]) > 0 else 0
        color_recall = stats["tp"] / (stats["tp"] + stats["fn"]) if (stats["tp"] + stats["fn"]) > 0 else 0
        color_mean_error = np.mean(stats["errors"]) if stats["errors"] else 0
        
        per_color_summary[color] = {
            "precision": color_precision,
            "recall": color_recall,
            "tp": stats["tp"],
            "fp": stats["fp"],
            "fn": stats["fn"],
            "mean_error_px": color_mean_error
        }
    
    metrics = {
        "overall": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "mean_error_px": mean_error,
            "std_error_px": std_error
        },
        "per_color": per_color_summary,
        "per_image": results_per_image
    }
    
    return metrics


def print_metrics(metrics: Dict):
    """Print metrics summary."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    overall = metrics["overall"]
    print(f"\nOverall Metrics:")
    print(f"  Precision: {overall['precision']:.4f}")
    print(f"  Recall:    {overall['recall']:.4f}")
    print(f"  F1 Score:  {overall['f1']:.4f}")
    print(f"  TP: {overall['tp']}, FP: {overall['fp']}, FN: {overall['fn']}")
    print(f"  Mean Center Error: {overall['mean_error_px']:.2f} px")
    print(f"  Std Center Error:  {overall['std_error_px']:.2f} px")
    
    print(f"\nPer-Color Metrics:")
    for color, stats in metrics["per_color"].items():
        print(f"  {color}:")
        print(f"    Precision: {stats['precision']:.4f}, Recall: {stats['recall']:.4f}")
        print(f"    TP: {stats['tp']}, FP: {stats['fp']}, FN: {stats['fn']}")
        print(f"    Mean Error: {stats['mean_error_px']:.2f} px")
    
    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate detector on labeled dataset")
    parser.add_argument("--images", "-i", required=True, help="Directory containing images")
    parser.add_argument("--labels", "-l", required=True, help="Path to labels JSON")
    parser.add_argument("--config", "-c", help="Path to config YAML")
    parser.add_argument("--out", "-o", help="Path to save metrics JSON")
    parser.add_argument("--threshold", "-t", type=float, default=30.0,
                       help="Match threshold in pixels (default: 30)")
    
    args = parser.parse_args()
    
    metrics = evaluate_dataset(
        args.images,
        args.labels,
        args.config,
        args.threshold
    )
    
    print_metrics(metrics)
    
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to: {args.out}")


if __name__ == "__main__":
    main()
