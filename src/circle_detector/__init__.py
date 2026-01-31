"""
Circle Detector - Traditional CV pipeline for detecting colored circles.

Detects circles in 5 colors: black, white, red, blue, green.
Uses Hough transform as primary detector with robust fallbacks.
"""

from .circle_detection import (
    CircleDetector,
    CircleDetection,
    CandidateRegion,
    DetectorConfig,
    DebugConfig,
    ColorConfirmConfig,
    ColorThresholdsConfig,
    HSVThreshold,
    LABThreshold,
    PreprocessConfig,
    DedupeConfig,
    GeometryConfig,
    HoughConfig,
    RANSACConfig,
    SizeConfig,
    ScoreConfig,
    annotate_image,
    create_detection_overlay,
    detect_circles,
    detect_circles_with_meta,
    load_config,
    save_config,
    visualize_masks,
)

__version__ = "0.1.0"

__all__ = [
    "detect_circles",
    "detect_circles_with_meta",
    "CircleDetector",
    "load_config",
    "save_config",
    "DetectorConfig",
    "PreprocessConfig",
    "ColorThresholdsConfig",
    "HSVThreshold",
    "LABThreshold",
    "GeometryConfig",
    "HoughConfig",
    "RANSACConfig",
    "ColorConfirmConfig",
    "DedupeConfig",
    "ScoreConfig",
    "DebugConfig",
    "CircleDetection",
    "CandidateRegion",
    "annotate_image",
    "visualize_masks",
    "create_detection_overlay",
]
