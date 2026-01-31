# Circle Detector

Traditional computer vision pipeline for detecting colored circles and their centers using Hough transform and robust fallback methods.

## Features

- **Color Detection**: Detects circles in 5 colors: black, white, red, blue, green
- **Robust Geometry**: Uses Hough circles as primary detector with ellipse fit, contour circularity, and RANSAC fallbacks
- **Occlusion Tolerant**: Handles partial occlusion up to 40% circumference
- **Perspective Tolerant**: Handles circles appearing as ellipses due to perspective
- **CPU-Only**: No GPU or neural networks required
- **Configurable**: All thresholds configurable via YAML

## Installation

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install package
pip install -e .

```

## Quick Start

### Python API

```python
import cv2
from circle_detector import detect_circles, load_config

# Load image
image = cv2.imread("path/to/image.jpg")

# Detect circles (uses default config)
detections = detect_circles(image)

# Each detection has: color, center_px
for det in detections:
    print(f"Color: {det['color']}, Center: ({det['center_px']['x']}, {det['center_px']['y']})")
```

### Pipeline Runner (Step-by-Step Trace)

```bash
# Place images in tests/test_images and run the full pipeline with a trace
python tests/run_pipeline.py

# Optional: use a custom config
python tests/run_pipeline.py --config config/circle_detector.yaml
```

## Output Format

```json
[
  {"color": "red", "center_px": {"x": 532, "y": 410}},
  {"color": "white", "center_px": {"x": 120, "y": 900}}
]
```

## Configuration

Edit `config/circle_detector.yaml` to customize:

- **Color thresholds**: HSV ranges for red/green/blue, LAB ranges for white/black
- **Size bounds**: Minimum and maximum radius in pixels
- **Geometry parameters**: Hough parameters, circularity thresholds, RANSAC settings
- **Preprocessing**: Blur type, CLAHE settings

### Using Calibration

If you know the pixels-per-cm ratio, you can set it in config to automatically derive size bounds from physical dimensions (5-30 cm diameter):

```yaml
size:
  pixels_per_cm: 10.0  # Set this based on your camera setup
```

## Tools

### Threshold Tuning

Interactive tool with OpenCV trackbars for tuning color thresholds:

```bash
python tools/tune_thresholds.py --image path/to/sample.jpg
```

### Dataset Evaluation

Evaluate detector performance on a labeled dataset:

```bash
python tools/eval_dataset.py --images folder/ --labels labels.json --out metrics.json
```

## Pipeline Overview

1. **Preprocessing**: Convert to HSV/LAB, optional CLAHE, blur
2. **Color Segmentation**: Generate binary masks for each target color
3. **Candidate Extraction**: Find connected components, extract ROIs
4. **Geometry Verification**: 
   - Primary: Hough circles in ROI
   - Fallback 1: Contour circularity
   - Fallback 2: Ellipse fit
   - Fallback 3: RANSAC circle fit
5. **Color Confirmation**: Verify color by sampling annulus around detected shape
6. **De-duplication**: Merge overlapping detections

## Testing

```bash
# Run the pipeline on all images in tests/test_images
python tests/run_pipeline.py
```

## Performance

- Target: <50 ms per 1080p image (typical scenes)
- Ceiling: <200 ms per 1080p image (difficult cases)

## License

MIT License
