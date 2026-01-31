"""
Circle Detector - Traditional CV pipeline for detecting colored circles.
Single-file implementation of the full detection pipeline.
"""

from __future__ import annotations

"""
Configuration loader with schema validation and defaults.
"""

from dataclasses import dataclass, field
from typing import Optional, Any
from pathlib import Path
import yaml


@dataclass
class PreprocessConfig:
    """Preprocessing configuration."""
    use_clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    blur_type: str = "gaussian"  # gaussian, median, bilateral, none
    blur_ksize: int = 5
    blur_sigma: float = 1.0  # For gaussian


@dataclass
class HSVThreshold:
    """HSV threshold range."""
    h_min: int = 0
    h_max: int = 180
    s_min: int = 0
    s_max: int = 255
    v_min: int = 0
    v_max: int = 255


@dataclass
class LABThreshold:
    """LAB threshold with chroma constraint."""
    l_min: int = 0
    l_max: int = 255
    chroma_max: float = 30.0  # Maximum chroma magnitude


@dataclass
class ColorThresholdsConfig:
    """Color thresholds for segmentation."""
    # Red requires two ranges due to hue wrap-around
    red_1: HSVThreshold = field(default_factory=lambda: HSVThreshold(
        h_min=0, h_max=10, s_min=100, s_max=255, v_min=50, v_max=255
    ))
    red_2: HSVThreshold = field(default_factory=lambda: HSVThreshold(
        h_min=160, h_max=180, s_min=100, s_max=255, v_min=50, v_max=255
    ))
    blue: HSVThreshold = field(default_factory=lambda: HSVThreshold(
        h_min=100, h_max=130, s_min=100, s_max=255, v_min=50, v_max=255
    ))
    green: HSVThreshold = field(default_factory=lambda: HSVThreshold(
        h_min=35, h_max=85, s_min=50, s_max=255, v_min=50, v_max=255
    ))
    white: LABThreshold = field(default_factory=lambda: LABThreshold(
        l_min=200, l_max=255, chroma_max=30.0
    ))
    black: LABThreshold = field(default_factory=lambda: LABThreshold(
        l_min=0, l_max=50, chroma_max=40.0
    ))


@dataclass
class MorphConfig:
    """Morphological operations configuration."""
    open_ksize: int = 5
    close_ksize: int = 5
    min_component_area_px: int = 100
    fill_holes: bool = True


@dataclass
class CandidatesConfig:
    """Candidate extraction configuration."""
    bbox_margin_px: int = 10
    min_area_px: int = 200
    max_area_px: int = 500000


@dataclass
class SizeConfig:
    """Size gating configuration."""
    min_radius_px: int = 10
    max_radius_px: int = 400
    pixels_per_cm: Optional[float] = None  # If set, derives bounds from cm
    
    def __post_init__(self):
        # If pixels_per_cm is set, derive radius bounds from 5-30 cm diameter
        if self.pixels_per_cm is not None and self.pixels_per_cm > 0:
            self.min_radius_px = int((self.pixels_per_cm * 5) / 2)
            self.max_radius_px = int((self.pixels_per_cm * 30) / 2)


@dataclass
class HoughConfig:
    """Hough circles configuration."""
    enable: bool = True
    dp: float = 1.2
    min_dist_px: int = 30
    param1: int = 100  # Canny upper threshold
    param2: int = 30   # Accumulator threshold
    min_radius_px: Optional[int] = None  # Uses size config if None
    max_radius_px: Optional[int] = None  # Uses size config if None
    median_blur_ksize: int = 5
    edge_support_band_px: int = 3
    min_edge_support_ratio: float = 0.3
    max_candidates_per_roi: int = 3


@dataclass
class GeometryConfig:
    """Geometry verification configuration."""
    circularity_min: float = 0.7
    axis_ratio_max: float = 1.6  # For perspective tolerance
    ellipse_min_points: int = 5
    ellipse_max_mean_residual_px: float = 5.0


@dataclass
class RANSACConfig:
    """RANSAC circle fitting configuration."""
    enable: bool = True
    iterations: int = 200
    inlier_thresh_px: float = 3.0
    inlier_min_ratio: float = 0.4
    min_arc_coverage_deg: float = 120.0  # Minimum arc for acceptance
    min_points: int = 20


@dataclass
class ColorConfirmConfig:
    """Color confirmation configuration."""
    annulus_inner_ratio: float = 0.8  # Inner radius as ratio of detected radius
    annulus_outer_ratio: float = 1.2  # Outer radius as ratio of detected radius
    sample_count: int = 32
    min_match_ratio: float = 0.6


@dataclass
class DedupeConfig:
    """De-duplication configuration."""
    merge_center_dist_px: float = 20.0
    merge_radius_diff_px: float = 15.0


@dataclass
class ScoreConfig:
    """Confidence scoring configuration."""
    confidence_min: float = 0.3
    weight_color: float = 0.3
    weight_shape: float = 0.4
    weight_support: float = 0.2
    weight_size: float = 0.1


@dataclass
class DebugConfig:
    """Debug configuration."""
    save_intermediates: bool = False
    output_dir: str = "debug_output"
    log_timings: bool = False


@dataclass
class DetectorConfig:
    """Complete detector configuration."""
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    thresholds: ColorThresholdsConfig = field(default_factory=ColorThresholdsConfig)
    morph: MorphConfig = field(default_factory=MorphConfig)
    candidates: CandidatesConfig = field(default_factory=CandidatesConfig)
    size: SizeConfig = field(default_factory=SizeConfig)
    hough: HoughConfig = field(default_factory=HoughConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    ransac: RANSACConfig = field(default_factory=RANSACConfig)
    color_confirm: ColorConfirmConfig = field(default_factory=ColorConfirmConfig)
    dedupe: DedupeConfig = field(default_factory=DedupeConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)


def _dict_to_dataclass(cls, data: dict) -> Any:
    """Recursively convert dictionary to dataclass."""
    if data is None:
        return cls()
    
    field_types = {f.name: f.type for f in cls.__dataclass_fields__.values()}
    kwargs = {}
    
    for key, value in data.items():
        if key in field_types:
            field_type = field_types[key]
            # Check if field type is a dataclass
            if hasattr(field_type, '__dataclass_fields__'):
                kwargs[key] = _dict_to_dataclass(field_type, value)
            else:
                kwargs[key] = value
    
    return cls(**kwargs)


def load_config(config_path: Optional[str] = None) -> DetectorConfig:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file. If None, uses defaults.
        
    Returns:
        DetectorConfig with loaded or default values
    """
    if config_path is None:
        return DetectorConfig()
    
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(path, 'r') as f:
        data = yaml.safe_load(f) or {}
    
    config = DetectorConfig()
    
    # Load each section
    if 'preprocess' in data:
        config.preprocess = _dict_to_dataclass(PreprocessConfig, data['preprocess'])
    
    if 'thresholds' in data:
        thresh_data = data['thresholds']
        if 'hsv' in thresh_data:
            hsv = thresh_data['hsv']
            if 'red_1' in hsv:
                config.thresholds.red_1 = _dict_to_dataclass(HSVThreshold, hsv['red_1'])
            if 'red_2' in hsv:
                config.thresholds.red_2 = _dict_to_dataclass(HSVThreshold, hsv['red_2'])
            if 'blue' in hsv:
                config.thresholds.blue = _dict_to_dataclass(HSVThreshold, hsv['blue'])
            if 'green' in hsv:
                config.thresholds.green = _dict_to_dataclass(HSVThreshold, hsv['green'])
        if 'lab' in thresh_data:
            lab = thresh_data['lab']
            if 'white' in lab:
                config.thresholds.white = _dict_to_dataclass(LABThreshold, lab['white'])
            if 'black' in lab:
                config.thresholds.black = _dict_to_dataclass(LABThreshold, lab['black'])
    
    if 'morph' in data:
        config.morph = _dict_to_dataclass(MorphConfig, data['morph'])
    
    if 'candidates' in data:
        config.candidates = _dict_to_dataclass(CandidatesConfig, data['candidates'])
    
    if 'size' in data:
        config.size = _dict_to_dataclass(SizeConfig, data['size'])
    
    if 'hough' in data:
        config.hough = _dict_to_dataclass(HoughConfig, data['hough'])
    
    if 'geometry' in data:
        config.geometry = _dict_to_dataclass(GeometryConfig, data['geometry'])
    
    if 'ransac' in data:
        config.ransac = _dict_to_dataclass(RANSACConfig, data['ransac'])
    
    if 'color_confirm' in data:
        config.color_confirm = _dict_to_dataclass(ColorConfirmConfig, data['color_confirm'])
    
    if 'dedupe' in data:
        config.dedupe = _dict_to_dataclass(DedupeConfig, data['dedupe'])
    
    if 'score' in data:
        config.score = _dict_to_dataclass(ScoreConfig, data['score'])
    
    if 'debug' in data:
        config.debug = _dict_to_dataclass(DebugConfig, data['debug'])
    
    return config


def save_config(config: DetectorConfig, config_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: DetectorConfig to save
        config_path: Path to save YAML file
    """
    from dataclasses import asdict
    
    data = {
        'preprocess': asdict(config.preprocess),
        'thresholds': {
            'hsv': {
                'red_1': asdict(config.thresholds.red_1),
                'red_2': asdict(config.thresholds.red_2),
                'blue': asdict(config.thresholds.blue),
                'green': asdict(config.thresholds.green),
            },
            'lab': {
                'white': asdict(config.thresholds.white),
                'black': asdict(config.thresholds.black),
            }
        },
        'morph': asdict(config.morph),
        'candidates': asdict(config.candidates),
        'size': asdict(config.size),
        'hough': asdict(config.hough),
        'geometry': asdict(config.geometry),
        'ransac': asdict(config.ransac),
        'color_confirm': asdict(config.color_confirm),
        'dedupe': asdict(config.dedupe),
        'score': asdict(config.score),
        'debug': asdict(config.debug),
    }
    
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

"""
Core data types for the circle detector.
"""

from dataclasses import dataclass, field
from typing import Optional, Any
import numpy as np


# Valid colors for detection
VALID_COLORS = frozenset({"black", "white", "red", "blue", "green"})


@dataclass
class CircleDetection:
    """
    A detected circle target.
    
    Attributes:
        color: One of 'black', 'white', 'red', 'blue', 'green'
        center_x: X coordinate of center in pixels (origin at top-left)
        center_y: Y coordinate of center in pixels (origin at top-left)
        confidence: Detection confidence score in [0, 1]
        meta: Additional metadata (radius, axes, method used, etc.)
    """
    color: str
    center_x: int
    center_y: int
    confidence: float = 0.0
    meta: dict = field(default_factory=dict)
    
    def __post_init__(self):
        if self.color not in VALID_COLORS:
            raise ValueError(f"Invalid color '{self.color}'. Must be one of {VALID_COLORS}")
        self.center_x = int(self.center_x)
        self.center_y = int(self.center_y)
        self.confidence = float(max(0.0, min(1.0, self.confidence)))
    
    def to_dict(self, include_meta: bool = False) -> dict:
        """
        Convert to output dictionary format.
        
        Args:
            include_meta: If True, include confidence and meta fields
            
        Returns:
            Dictionary with color and center_px (and optionally confidence/meta)
        """
        result = {
            "color": self.color,
            "center_px": {"x": self.center_x, "y": self.center_y}
        }
        if include_meta:
            result["confidence"] = self.confidence
            result["meta"] = self.meta
        return result
    
    @classmethod
    def from_dict(cls, data: dict) -> "CircleDetection":
        """Create CircleDetection from dictionary."""
        return cls(
            color=data["color"],
            center_x=data["center_px"]["x"],
            center_y=data["center_px"]["y"],
            confidence=data.get("confidence", 0.0),
            meta=data.get("meta", {})
        )


@dataclass
class CandidateRegion:
    """
    A candidate region extracted from color segmentation.
    
    Attributes:
        color_hint: The color this candidate is associated with
        bbox: Bounding box (x, y, w, h) in original image coordinates
        roi_bgr: Cropped BGR image of the ROI
        roi_mask: Binary mask of the candidate within the ROI
        offset: (x0, y0) offset of ROI top-left in original image
        contour: Original contour points (in original image coordinates)
        area: Area of the contour in pixels
    """
    color_hint: str
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    roi_bgr: np.ndarray
    roi_mask: np.ndarray
    offset: tuple[int, int]  # (x0, y0)
    contour: np.ndarray
    area: float
    
    def __post_init__(self):
        if self.color_hint not in VALID_COLORS:
            raise ValueError(f"Invalid color_hint '{self.color_hint}'. Must be one of {VALID_COLORS}")


@dataclass
class GeometryResult:
    """
    Result from geometry verification.
    
    Attributes:
        success: Whether geometry verification passed
        center_x: X coordinate of center in original image
        center_y: Y coordinate of center in original image
        radius: Estimated radius (or mean of ellipse axes)
        confidence: Confidence score from geometry verification
        method: Which method succeeded ('hough', 'circularity', 'ellipse', 'ransac')
        meta: Additional geometry metadata
    """
    success: bool
    center_x: float = 0.0
    center_y: float = 0.0
    radius: float = 0.0
    confidence: float = 0.0
    method: str = ""
    meta: dict = field(default_factory=dict)


@dataclass 
class ColorConfirmResult:
    """
    Result from color confirmation.
    
    Attributes:
        confirmed: Whether color was confirmed
        color: The confirmed (possibly reassigned) color
        score: Match score for the color
    """
    confirmed: bool
    color: str
    score: float = 0.0

"""
Stage A: Pre-processing module.

Handles:
- Color space conversions (HSV, LAB)
- Denoising (blur)
- Optional illumination normalization (CLAHE)
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional



@dataclass
class PreprocessResult:
    """Result from preprocessing stage."""
    img_bgr: np.ndarray       # Original or normalized BGR
    img_hsv: np.ndarray       # HSV color space
    img_lab: np.ndarray       # LAB color space
    img_gray: np.ndarray      # Grayscale
    

def apply_blur(image: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """
    Apply blur to image for noise reduction.
    
    Args:
        image: Input image (any color space)
        config: Preprocessing configuration
        
    Returns:
        Blurred image
    """
    blur_type = config.blur_type.lower()
    ksize = config.blur_ksize
    
    # Ensure kernel size is odd
    if ksize % 2 == 0:
        ksize += 1
    
    if blur_type == "none":
        return image.copy()
    elif blur_type == "gaussian":
        return cv2.GaussianBlur(image, (ksize, ksize), config.blur_sigma)
    elif blur_type == "median":
        return cv2.medianBlur(image, ksize)
    elif blur_type == "bilateral":
        return cv2.bilateralFilter(image, ksize, 75, 75)
    else:
        # Default to gaussian
        return cv2.GaussianBlur(image, (ksize, ksize), config.blur_sigma)


def apply_clahe(img_bgr: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) on L channel.
    
    Args:
        img_bgr: Input BGR image
        config: Preprocessing configuration
        
    Returns:
        Normalized BGR image
    """
    # Convert to LAB
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    
    # Split channels
    l_channel, a_channel, b_channel = cv2.split(img_lab)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=(config.clahe_grid_size, config.clahe_grid_size)
    )
    l_normalized = clahe.apply(l_channel)
    
    # Merge back
    img_lab_normalized = cv2.merge([l_normalized, a_channel, b_channel])
    
    # Convert back to BGR
    return cv2.cvtColor(img_lab_normalized, cv2.COLOR_LAB2BGR)


def preprocess(img_bgr: np.ndarray, config: PreprocessConfig) -> PreprocessResult:
    """
    Run full preprocessing pipeline.
    
    Args:
        img_bgr: Input BGR image (OpenCV default format)
        config: Preprocessing configuration
        
    Returns:
        PreprocessResult with all color space conversions
    """
    # Validate input
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Input image is empty or None")
    
    if len(img_bgr.shape) != 3 or img_bgr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {img_bgr.shape}")
    
    # Apply blur first for denoising
    img_blurred = apply_blur(img_bgr, config)
    
    # Optional CLAHE normalization
    if config.use_clahe:
        img_normalized = apply_clahe(img_blurred, config)
    else:
        img_normalized = img_blurred
    
    # Convert to different color spaces
    img_hsv = cv2.cvtColor(img_normalized, cv2.COLOR_BGR2HSV)
    img_lab = cv2.cvtColor(img_normalized, cv2.COLOR_BGR2LAB)
    img_gray = cv2.cvtColor(img_normalized, cv2.COLOR_BGR2GRAY)
    
    return PreprocessResult(
        img_bgr=img_normalized,
        img_hsv=img_hsv,
        img_lab=img_lab,
        img_gray=img_gray
    )

"""
Stage B: Color segmentation (mask generation).

Generates binary masks for each target color:
- Red, Blue, Green: HSV thresholding
- White, Black: LAB thresholding with chroma gating
"""

import cv2
import numpy as np
from typing import Dict



def threshold_hsv(img_hsv: np.ndarray, thresh: HSVThreshold) -> np.ndarray:
    """
    Apply HSV thresholding.
    
    Args:
        img_hsv: Image in HSV color space
        thresh: HSV threshold configuration
        
    Returns:
        Binary mask
    """
    lower = np.array([thresh.h_min, thresh.s_min, thresh.v_min], dtype=np.uint8)
    upper = np.array([thresh.h_max, thresh.s_max, thresh.v_max], dtype=np.uint8)
    return cv2.inRange(img_hsv, lower, upper)


def threshold_lab_chroma(img_lab: np.ndarray, thresh: LABThreshold) -> np.ndarray:
    """
    Apply LAB thresholding with chroma magnitude gating.
    
    Chroma magnitude C = sqrt((a - 128)^2 + (b - 128)^2)
    This separates achromatic colors (white/black) from chromatic ones.
    
    Args:
        img_lab: Image in LAB color space (OpenCV format: L in [0,255])
        thresh: LAB threshold configuration
        
    Returns:
        Binary mask
    """
    # Split channels
    l_channel = img_lab[:, :, 0].astype(np.float32)
    a_channel = img_lab[:, :, 1].astype(np.float32)
    b_channel = img_lab[:, :, 2].astype(np.float32)
    
    # Compute chroma magnitude (distance from neutral gray in a-b plane)
    # In OpenCV LAB, neutral is at a=128, b=128
    chroma = np.sqrt((a_channel - 128) ** 2 + (b_channel - 128) ** 2)
    
    # Create mask based on L bounds and chroma constraint
    l_mask = (l_channel >= thresh.l_min) & (l_channel <= thresh.l_max)
    chroma_mask = chroma <= thresh.chroma_max
    
    # Combine conditions
    mask = (l_mask & chroma_mask).astype(np.uint8) * 255
    
    return mask


def cleanup_mask(mask: np.ndarray, config: MorphConfig) -> np.ndarray:
    """
    Apply morphological cleanup to a binary mask.
    
    Args:
        mask: Binary mask (0 or 255)
        config: Morphological configuration
        
    Returns:
        Cleaned binary mask
    """
    # Opening: remove small noise (erode then dilate)
    if config.open_ksize > 0:
        kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            (config.open_ksize, config.open_ksize)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    
    # Closing: fill small gaps (dilate then erode)
    if config.close_ksize > 0:
        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (config.close_ksize, config.close_ksize)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    
    # Remove small connected components
    if config.min_component_area_px > 0:
        mask = remove_small_components(mask, config.min_component_area_px)
    
    # Optional hole filling
    if config.fill_holes:
        mask = fill_holes(mask)
    
    return mask


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """
    Remove connected components smaller than min_area.
    
    Args:
        mask: Binary mask
        min_area: Minimum area in pixels
        
    Returns:
        Mask with small components removed
    """
    # Find connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    # Create output mask
    output = np.zeros_like(mask)
    
    # Keep components larger than min_area (skip label 0 which is background)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            output[labels == i] = 255
    
    return output


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """
    Fill holes in binary mask using contour filling.
    
    Args:
        mask: Binary mask
        
    Returns:
        Mask with holes filled
    """
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Fill contours
    output = np.zeros_like(mask)
    cv2.drawContours(output, contours, -1, 255, cv2.FILLED)
    
    return output


def generate_color_masks(
    img_hsv: np.ndarray,
    img_lab: np.ndarray,
    color_config: ColorThresholdsConfig,
    morph_config: MorphConfig
) -> Dict[str, np.ndarray]:
    """
    Generate binary masks for all target colors.
    
    Args:
        img_hsv: Image in HSV color space
        img_lab: Image in LAB color space
        color_config: Color threshold configuration
        morph_config: Morphological cleanup configuration
        
    Returns:
        Dictionary mapping color name to binary mask
    """
    masks = {}
    
    # Red: Two ranges due to hue wrap-around (red spans 0 deg and 360 deg)
    mask_red_1 = threshold_hsv(img_hsv, color_config.red_1)
    mask_red_2 = threshold_hsv(img_hsv, color_config.red_2)
    masks["red"] = cleanup_mask(cv2.bitwise_or(mask_red_1, mask_red_2), morph_config)
    
    # Blue
    masks["blue"] = cleanup_mask(threshold_hsv(img_hsv, color_config.blue), morph_config)
    
    # Green
    masks["green"] = cleanup_mask(threshold_hsv(img_hsv, color_config.green), morph_config)
    
    # White: LAB with high L and low chroma
    masks["white"] = cleanup_mask(threshold_lab_chroma(img_lab, color_config.white), morph_config)
    
    # Black: LAB with low L and low chroma
    masks["black"] = cleanup_mask(threshold_lab_chroma(img_lab, color_config.black), morph_config)
    
    return masks

"""
Stage C: Candidate extraction.

Extracts candidate regions from color masks for geometry verification.
"""

import cv2
import numpy as np
from typing import List, Dict



def extract_candidates(
    img_bgr: np.ndarray,
    masks: Dict[str, np.ndarray],
    config: CandidatesConfig
) -> List[CandidateRegion]:
    """
    Extract candidate regions from color masks.
    
    For each color mask:
    1. Find contours
    2. Filter by area
    3. Extract ROI with margin
    
    Args:
        img_bgr: Original BGR image
        masks: Dictionary of color -> binary mask
        config: Candidate extraction configuration
        
    Returns:
        List of CandidateRegion objects
    """
    candidates = []
    img_h, img_w = img_bgr.shape[:2]
    
    for color, mask in masks.items():
        # Skip empty masks
        if mask is None or np.sum(mask) == 0:
            continue
        
        # Find contours
        contours, _ = cv2.findContours(
            mask, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            # Compute area
            area = cv2.contourArea(contour)
            
            # Filter by area bounds
            if area < config.min_area_px or area > config.max_area_px:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Expand bbox with margin (clamp to image bounds)
            margin = config.bbox_margin_px
            x0 = max(0, x - margin)
            y0 = max(0, y - margin)
            x1 = min(img_w, x + w + margin)
            y1 = min(img_h, y + h + margin)
            
            # Extract ROI
            roi_bgr = img_bgr[y0:y1, x0:x1].copy()
            roi_mask = mask[y0:y1, x0:x1].copy()
            
            # Skip if ROI is too small
            if roi_bgr.shape[0] < 5 or roi_bgr.shape[1] < 5:
                continue
            
            # Offset contour to ROI coordinates for local processing
            # (but store original contour for coordinate conversion)
            
            candidate = CandidateRegion(
                color_hint=color,
                bbox=(x, y, w, h),
                roi_bgr=roi_bgr,
                roi_mask=roi_mask,
                offset=(x0, y0),
                contour=contour,
                area=area
            )
            candidates.append(candidate)
    
    return candidates


def get_contour_in_roi(contour: np.ndarray, offset: tuple) -> np.ndarray:
    """
    Transform contour coordinates to ROI local coordinates.
    
    Args:
        contour: Contour in original image coordinates
        offset: (x0, y0) offset of ROI in original image
        
    Returns:
        Contour in ROI local coordinates
    """
    x0, y0 = offset
    local_contour = contour.copy()
    local_contour[:, :, 0] -= x0
    local_contour[:, :, 1] -= y0
    return local_contour


def roi_to_image_coords(cx: float, cy: float, offset: tuple) -> tuple:
    """
    Convert ROI local coordinates to original image coordinates.
    
    Args:
        cx: X coordinate in ROI
        cy: Y coordinate in ROI
        offset: (x0, y0) offset of ROI in original image
        
    Returns:
        (cx_img, cy_img) in original image coordinates
    """
    x0, y0 = offset
    return (cx + x0, cy + y0)

"""
Stage D, Path D0: HoughCircles inside ROI (primary proposer).

Uses OpenCV's Hough circle transform to detect circles within candidate ROIs.
"""

import cv2
import numpy as np
from typing import List, Optional
import math



def compute_edge_support_ratio(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    band_px: int = 3,
    num_samples: int = 36
) -> float:
    """
    Compute the ratio of circle circumference points that are near edges.
    
    Args:
        gray: Grayscale image
        cx, cy: Circle center
        radius: Circle radius
        band_px: Distance threshold for edge proximity
        num_samples: Number of points to sample on circumference
        
    Returns:
        Ratio in [0, 1] of supported circumference points
    """
    h, w = gray.shape[:2]
    
    # Compute edges
    edges = cv2.Canny(gray, 50, 150)
    
    # Dilate edges to create support band
    kernel = np.ones((band_px * 2 + 1, band_px * 2 + 1), np.uint8)
    edge_band = cv2.dilate(edges, kernel, iterations=1)
    
    # Sample points on circumference
    supported = 0
    total = 0
    
    for i in range(num_samples):
        angle = 2 * math.pi * i / num_samples
        px = int(cx + radius * math.cos(angle))
        py = int(cy + radius * math.sin(angle))
        
        # Check bounds
        if 0 <= px < w and 0 <= py < h:
            total += 1
            if edge_band[py, px] > 0:
                supported += 1
    
    if total == 0:
        return 0.0
    
    return supported / total


def detect_hough_circles(
    candidate: CandidateRegion,
    hough_config: HoughConfig,
    size_config: SizeConfig
) -> List[GeometryResult]:
    """
    Detect circles in candidate ROI using Hough transform.
    
    Args:
        candidate: Candidate region to process
        hough_config: Hough detection configuration
        size_config: Size bounds configuration
        
    Returns:
        List of GeometryResult for detected circles
    """
    if not hough_config.enable:
        return []
    
    roi_bgr = candidate.roi_bgr
    roi_mask = candidate.roi_mask
    offset = candidate.offset
    
    # Convert to grayscale
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    
    # Apply mask to reduce clutter (set outside regions to 0)
    gray_masked = cv2.bitwise_and(gray, roi_mask)
    
    # Apply median blur (helps Hough)
    ksize = hough_config.median_blur_ksize
    if ksize % 2 == 0:
        ksize += 1
    gray_blurred = cv2.medianBlur(gray_masked, ksize)
    
    # Determine radius bounds
    min_radius = hough_config.min_radius_px or size_config.min_radius_px
    max_radius = hough_config.max_radius_px or size_config.max_radius_px
    
    # Constrain max radius to ROI dimensions
    roi_h, roi_w = gray.shape[:2]
    max_radius = min(max_radius, roi_h // 2, roi_w // 2)
    
    if min_radius >= max_radius:
        return []
    
    # Run Hough circles
    circles = cv2.HoughCircles(
        gray_blurred,
        cv2.HOUGH_GRADIENT,
        dp=hough_config.dp,
        minDist=hough_config.min_dist_px,
        param1=hough_config.param1,
        param2=hough_config.param2,
        minRadius=min_radius,
        maxRadius=max_radius
    )
    
    if circles is None:
        return []
    
    results = []
    circles = circles[0]  # Remove extra dimension
    
    # Process up to max_candidates_per_roi
    for i, (cx_roi, cy_roi, radius) in enumerate(circles):
        if i >= hough_config.max_candidates_per_roi:
            break
        
        # Compute edge support ratio
        support_ratio = compute_edge_support_ratio(
            gray,
            cx_roi, cy_roi, radius,
            band_px=hough_config.edge_support_band_px
        )
        
        # Check minimum support
        if support_ratio < hough_config.min_edge_support_ratio:
            continue
        
        # Check radius bounds
        if radius < min_radius or radius > max_radius:
            continue
        
        # Convert to original image coordinates
        cx_img = cx_roi + offset[0]
        cy_img = cy_roi + offset[1]
        
        # Compute confidence based on support ratio
        confidence = support_ratio
        
        result = GeometryResult(
            success=True,
            center_x=float(cx_img),
            center_y=float(cy_img),
            radius=float(radius),
            confidence=confidence,
            method="hough",
            meta={
                "support_ratio": support_ratio,
                "cx_roi": float(cx_roi),
                "cy_roi": float(cy_roi)
            }
        )
        results.append(result)
    
    return results

"""
Stage D, Path D1: Contour circularity (fast path for full circles).

Uses contour circularity metric and moments for center estimation.
"""

import cv2
import numpy as np
import math



def compute_circularity(contour: np.ndarray) -> float:
    """
    Compute circularity metric for a contour.
    
    Circularity = 4 * pi * Area / Perimeter^2
    
    A perfect circle has circularity = 1.0
    
    Args:
        contour: Contour points
        
    Returns:
        Circularity value in [0, 1]
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, closed=True)
    
    if perimeter == 0:
        return 0.0
    
    circularity = (4 * math.pi * area) / (perimeter ** 2)
    return min(1.0, circularity)  # Clamp to [0, 1]


def compute_moments_centroid(contour: np.ndarray) -> tuple:
    """
    Compute centroid using image moments.
    
    Args:
        contour: Contour points
        
    Returns:
        (cx, cy) centroid coordinates, or (None, None) if invalid
    """
    moments = cv2.moments(contour)
    
    if moments["m00"] == 0:
        return (None, None)
    
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    
    return (cx, cy)


def estimate_radius_from_area(area: float) -> float:
    """
    Estimate circle radius from area assuming perfect circle.
    
    Args:
        area: Contour area
        
    Returns:
        Estimated radius
    """
    if area <= 0:
        return 0.0
    return math.sqrt(area / math.pi)


def detect_by_circularity(
    candidate: CandidateRegion,
    geom_config: GeometryConfig,
    size_config: SizeConfig
) -> GeometryResult:
    """
    Detect circle using contour circularity and moments.
    
    This is a fast path for clean, full circles.
    
    Args:
        candidate: Candidate region to process
        geom_config: Geometry configuration
        size_config: Size bounds configuration
        
    Returns:
        GeometryResult indicating success/failure
    """
    contour = candidate.contour
    
    # Check contour has enough points
    if len(contour) < 5:
        return GeometryResult(success=False, method="circularity")
    
    # Compute circularity
    circularity = compute_circularity(contour)
    
    # Check circularity threshold
    if circularity < geom_config.circularity_min:
        return GeometryResult(
            success=False,
            method="circularity",
            meta={"circularity": circularity}
        )
    
    # Compute centroid (already in original image coordinates)
    cx, cy = compute_moments_centroid(contour)
    
    if cx is None or cy is None:
        return GeometryResult(success=False, method="circularity")
    
    # Estimate radius from area
    radius = estimate_radius_from_area(candidate.area)
    
    # Check radius bounds
    if radius < size_config.min_radius_px or radius > size_config.max_radius_px:
        return GeometryResult(
            success=False,
            method="circularity",
            meta={"circularity": circularity, "radius": radius}
        )
    
    # Confidence based on circularity
    confidence = circularity
    
    return GeometryResult(
        success=True,
        center_x=float(cx),
        center_y=float(cy),
        radius=float(radius),
        confidence=confidence,
        method="circularity",
        meta={
            "circularity": circularity
        }
    )

"""
Stage D, Path D2: Ellipse fit (perspective tolerant).

Uses OpenCV's ellipse fitting for circles viewed at an angle.
"""

import cv2
import numpy as np
import math



def compute_ellipse_residual(contour: np.ndarray, ellipse: tuple) -> float:
    """
    Compute mean distance from contour points to fitted ellipse.
    
    Args:
        contour: Contour points
        ellipse: Fitted ellipse ((cx, cy), (width, height), angle)
        
    Returns:
        Mean residual distance in pixels
    """
    center, axes, angle = ellipse
    cx, cy = center
    a = axes[0] / 2  # Semi-major axis
    b = axes[1] / 2  # Semi-minor axis
    
    if a == 0 or b == 0:
        return float('inf')
    
    # Convert angle to radians
    angle_rad = math.radians(angle)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    
    total_dist = 0.0
    count = 0
    
    for point in contour:
        px, py = point[0]
        
        # Translate to ellipse center
        dx = px - cx
        dy = py - cy
        
        # Rotate to align with ellipse axes
        rx = dx * cos_a + dy * sin_a
        ry = -dx * sin_a + dy * cos_a
        
        # Compute distance from ellipse boundary
        # For a point (rx, ry), the closest point on ellipse is approximated
        # using the ellipse equation: (rx/a)^2 + (ry/b)^2 = 1
        
        # Normalized distance from center
        norm_dist = math.sqrt((rx / a) ** 2 + (ry / b) ** 2) if (a > 0 and b > 0) else float('inf')
        
        if norm_dist > 0:
            # Scale to get actual distance
            actual_dist = abs(math.sqrt(rx**2 + ry**2) - math.sqrt(rx**2 + ry**2) / norm_dist)
            total_dist += actual_dist
            count += 1
    
    if count == 0:
        return float('inf')
    
    return total_dist / count


def fit_ellipse_to_candidate(
    candidate: CandidateRegion,
    geom_config: GeometryConfig,
    size_config: SizeConfig
) -> GeometryResult:
    """
    Fit ellipse to candidate contour.
    
    Useful for circles viewed at an angle (perspective distortion).
    
    Args:
        candidate: Candidate region to process
        geom_config: Geometry configuration
        size_config: Size bounds configuration
        
    Returns:
        GeometryResult indicating success/failure
    """
    contour = candidate.contour
    
    # Need at least 5 points for ellipse fitting
    if len(contour) < geom_config.ellipse_min_points:
        return GeometryResult(
            success=False,
            method="ellipse",
            meta={"error": "insufficient_points", "points": len(contour)}
        )
    
    try:
        # Fit ellipse
        ellipse = cv2.fitEllipse(contour)
    except cv2.error:
        return GeometryResult(
            success=False,
            method="ellipse",
            meta={"error": "fit_failed"}
        )
    
    center, axes, angle = ellipse
    cx, cy = center
    width, height = axes  # Major and minor axis lengths
    
    # Check for valid ellipse
    if width == 0 or height == 0:
        return GeometryResult(
            success=False,
            method="ellipse",
            meta={"error": "zero_axis"}
        )
    
    # Compute axis ratio (perspective tolerance check)
    axis_ratio = max(width, height) / min(width, height)
    
    if axis_ratio > geom_config.axis_ratio_max:
        return GeometryResult(
            success=False,
            method="ellipse",
            meta={
                "axis_ratio": axis_ratio,
                "max_allowed": geom_config.axis_ratio_max
            }
        )
    
    # Compute mean residual
    mean_residual = compute_ellipse_residual(contour, ellipse)
    
    if mean_residual > geom_config.ellipse_max_mean_residual_px:
        return GeometryResult(
            success=False,
            method="ellipse",
            meta={
                "mean_residual": mean_residual,
                "max_allowed": geom_config.ellipse_max_mean_residual_px
            }
        )
    
    # Estimate equivalent circle radius (mean of semi-axes)
    radius = (width + height) / 4  # Average of semi-axes
    
    # Check radius bounds
    if radius < size_config.min_radius_px or radius > size_config.max_radius_px:
        return GeometryResult(
            success=False,
            method="ellipse",
            meta={"radius": radius, "out_of_bounds": True}
        )
    
    # Confidence based on axis ratio (closer to 1 = higher confidence)
    # and residual
    axis_confidence = 1.0 / axis_ratio  # 1.0 for circle, lower for ellipse
    residual_confidence = max(0.0, 1.0 - mean_residual / geom_config.ellipse_max_mean_residual_px)
    confidence = (axis_confidence + residual_confidence) / 2
    
    return GeometryResult(
        success=True,
        center_x=float(cx),
        center_y=float(cy),
        radius=float(radius),
        confidence=confidence,
        method="ellipse",
        meta={
            "axis_ratio": axis_ratio,
            "major_axis": max(width, height),
            "minor_axis": min(width, height),
            "angle": angle,
            "mean_residual": mean_residual
        }
    )

"""
Stage D, Path D3: Edge-based robust circle fit (occlusion tolerant).

Uses RANSAC for robust circle fitting from edge points.
"""

import cv2
import numpy as np
import math
from typing import Optional, Tuple



def fit_circle_3points(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """
    Fit circle through 3 points.
    
    Args:
        p1, p2, p3: Points as (x, y) arrays
        
    Returns:
        (cx, cy, radius) or None if points are collinear
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    
    # Compute determinant for collinearity check
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    
    if abs(d) < 1e-10:
        return None  # Points are collinear
    
    # Compute center
    ux = ((x1**2 + y1**2) * (y2 - y3) + (x2**2 + y2**2) * (y3 - y1) + (x3**2 + y3**2) * (y1 - y2)) / d
    uy = ((x1**2 + y1**2) * (x3 - x2) + (x2**2 + y2**2) * (x1 - x3) + (x3**2 + y3**2) * (x2 - x1)) / d
    
    # Compute radius
    radius = math.sqrt((x1 - ux)**2 + (y1 - uy)**2)
    
    return (ux, uy, radius)


def fit_circle_least_squares(points: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """
    Fit circle to points using least squares.
    
    Args:
        points: Nx2 array of (x, y) points
        
    Returns:
        (cx, cy, radius) or None if fit fails
    """
    n = len(points)
    if n < 3:
        return None
    
    # Build system of equations
    # (x - cx)^2 + (y - cy)^2 = r^2
    # Expand: x^2 - 2*cx*x + cx^2 + y^2 - 2*cy*y + cy^2 = r^2
    # Let c = cx^2 + cy^2 - r^2
    # Then: -2*cx*x - 2*cy*y + c = -(x^2 + y^2)
    # Linear system: [2x, 2y, 1] * [cx, cy, -c]^T = x^2 + y^2
    
    A = np.zeros((n, 3))
    b = np.zeros(n)
    
    for i, (x, y) in enumerate(points):
        A[i] = [2 * x, 2 * y, 1]
        b[i] = x**2 + y**2
    
    try:
        # Solve least squares
        result, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, c = result
        
        # Compute radius
        r_squared = cx**2 + cy**2 - c
        if r_squared < 0:
            return None
        
        radius = math.sqrt(r_squared)
        return (cx, cy, radius)
    except np.linalg.LinAlgError:
        return None


def compute_arc_coverage(
    points: np.ndarray,
    cx: float,
    cy: float,
    inlier_thresh: float
) -> float:
    """
    Compute arc coverage in degrees from inlier points.
    
    Args:
        points: Nx2 array of edge points
        cx, cy: Circle center
        inlier_thresh: Threshold for inlier classification
        
    Returns:
        Arc coverage in degrees
    """
    # Compute angles of all points relative to center
    angles = []
    for x, y in points:
        angle = math.atan2(y - cy, x - cx)
        angles.append(angle)
    
    if len(angles) < 2:
        return 0.0
    
    # Sort angles
    angles = sorted(angles)
    
    # Find largest gap
    max_gap = 0.0
    for i in range(len(angles)):
        gap = angles[(i + 1) % len(angles)] - angles[i]
        if gap < 0:
            gap += 2 * math.pi
        max_gap = max(max_gap, gap)
    
    # Coverage is 360 - largest gap (in degrees)
    coverage = 360.0 - math.degrees(max_gap)
    return max(0.0, coverage)


def ransac_circle_fit(
    candidate: CandidateRegion,
    ransac_config: RANSACConfig,
    size_config: SizeConfig
) -> GeometryResult:
    """
    Fit circle to edge points using RANSAC.
    
    Robust to occlusion and noise.
    
    Args:
        candidate: Candidate region to process
        ransac_config: RANSAC configuration
        size_config: Size bounds configuration
        
    Returns:
        GeometryResult indicating success/failure
    """
    if not ransac_config.enable:
        return GeometryResult(success=False, method="ransac")
    
    roi_bgr = candidate.roi_bgr
    roi_mask = candidate.roi_mask
    offset = candidate.offset
    
    # Convert to grayscale
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    
    # Compute edges
    edges = cv2.Canny(gray, 50, 150)
    
    # Restrict edges to dilated mask region
    kernel = np.ones((5, 5), np.uint8)
    dilated_mask = cv2.dilate(roi_mask, kernel, iterations=2)
    edges = cv2.bitwise_and(edges, dilated_mask)
    
    # Extract edge points
    edge_points = np.column_stack(np.where(edges > 0))  # (y, x) format
    edge_points = edge_points[:, ::-1]  # Convert to (x, y)
    
    if len(edge_points) < ransac_config.min_points:
        return GeometryResult(
            success=False,
            method="ransac",
            meta={"error": "insufficient_edge_points", "points": len(edge_points)}
        )
    
    # RANSAC loop
    best_inliers = []
    best_circle = None
    best_inlier_count = 0
    
    n_points = len(edge_points)
    
    for _ in range(ransac_config.iterations):
        # Random sample 3 points
        indices = np.random.choice(n_points, 3, replace=False)
        p1, p2, p3 = edge_points[indices]
        
        # Fit circle through 3 points
        circle = fit_circle_3points(p1, p2, p3)
        if circle is None:
            continue
        
        cx, cy, radius = circle
        
        # Check radius bounds (in ROI coordinates)
        if radius < size_config.min_radius_px or radius > size_config.max_radius_px:
            continue
        
        # Count inliers
        distances = np.sqrt((edge_points[:, 0] - cx)**2 + (edge_points[:, 1] - cy)**2)
        residuals = np.abs(distances - radius)
        inlier_mask = residuals < ransac_config.inlier_thresh_px
        inlier_count = np.sum(inlier_mask)
        
        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_circle = circle
            best_inliers = edge_points[inlier_mask]
    
    if best_circle is None or len(best_inliers) < ransac_config.min_points:
        return GeometryResult(
            success=False,
            method="ransac",
            meta={"error": "no_good_fit"}
        )
    
    # Refine with least squares on inliers
    refined = fit_circle_least_squares(best_inliers)
    if refined is not None:
        cx, cy, radius = refined
    else:
        cx, cy, radius = best_circle
    
    # Check radius bounds again after refinement
    if radius < size_config.min_radius_px or radius > size_config.max_radius_px:
        return GeometryResult(
            success=False,
            method="ransac",
            meta={"radius": radius, "out_of_bounds": True}
        )
    
    # Compute inlier ratio
    inlier_ratio = best_inlier_count / n_points
    
    if inlier_ratio < ransac_config.inlier_min_ratio:
        return GeometryResult(
            success=False,
            method="ransac",
            meta={"inlier_ratio": inlier_ratio, "required": ransac_config.inlier_min_ratio}
        )
    
    # Compute arc coverage
    arc_coverage = compute_arc_coverage(best_inliers, cx, cy, ransac_config.inlier_thresh_px)
    
    if arc_coverage < ransac_config.min_arc_coverage_deg:
        return GeometryResult(
            success=False,
            method="ransac",
            meta={
                "arc_coverage": arc_coverage,
                "required": ransac_config.min_arc_coverage_deg
            }
        )
    
    # Convert to original image coordinates
    cx_img = cx + offset[0]
    cy_img = cy + offset[1]
    
    # Confidence based on inlier ratio and arc coverage
    inlier_conf = inlier_ratio
    arc_conf = arc_coverage / 360.0
    confidence = (inlier_conf + arc_conf) / 2
    
    return GeometryResult(
        success=True,
        center_x=float(cx_img),
        center_y=float(cy_img),
        radius=float(radius),
        confidence=confidence,
        method="ransac",
        meta={
            "inlier_ratio": inlier_ratio,
            "inlier_count": best_inlier_count,
            "total_edge_points": n_points,
            "arc_coverage_deg": arc_coverage
        }
    )

"""
Stage E: Post color confirmation.

Confirms and optionally reassigns color by sampling pixels around the detected shape.
"""

import cv2
import numpy as np
import math
from typing import Dict, Tuple


def sample_annulus_points(
    cx: float,
    cy: float,
    inner_radius: float,
    outer_radius: float,
    num_samples: int,
    img_shape: Tuple[int, int]
) -> np.ndarray:
    """
    Generate sample points in an annulus around a center.
    
    Args:
        cx, cy: Center coordinates
        inner_radius: Inner radius of annulus
        outer_radius: Outer radius of annulus
        num_samples: Number of points to sample
        img_shape: (height, width) of image for bounds checking
        
    Returns:
        Nx2 array of valid (x, y) sample points
    """
    h, w = img_shape
    points = []
    
    # Sample at different radii and angles
    radii = np.linspace(inner_radius, outer_radius, 3)
    angles_per_radius = num_samples // 3
    
    for radius in radii:
        for i in range(angles_per_radius):
            angle = 2 * math.pi * i / angles_per_radius
            px = int(cx + radius * math.cos(angle))
            py = int(cy + radius * math.sin(angle))
            
            # Check bounds
            if 0 <= px < w and 0 <= py < h:
                points.append([px, py])
    
    return np.array(points, dtype=np.int32)


def check_hsv_match(pixel_hsv: np.ndarray, thresh: HSVThreshold) -> bool:
    """Check if HSV pixel matches threshold range."""
    h, s, v = pixel_hsv
    return (thresh.h_min <= h <= thresh.h_max and
            thresh.s_min <= s <= thresh.s_max and
            thresh.v_min <= v <= thresh.v_max)


def check_lab_match(pixel_lab: np.ndarray, thresh: LABThreshold) -> bool:
    """Check if LAB pixel matches threshold with chroma constraint."""
    l, a, b = pixel_lab
    chroma = math.sqrt((a - 128) ** 2 + (b - 128) ** 2)
    return thresh.l_min <= l <= thresh.l_max and chroma <= thresh.chroma_max


def compute_color_match_score(
    img_hsv: np.ndarray,
    img_lab: np.ndarray,
    sample_points: np.ndarray,
    color: str,
    color_config: ColorThresholdsConfig
) -> float:
    """
    Compute match score for a specific color.
    
    Args:
        img_hsv: Image in HSV
        img_lab: Image in LAB
        sample_points: Nx2 array of sample points
        color: Target color to check
        color_config: Color threshold configuration
        
    Returns:
        Match score in [0, 1]
    """
    if len(sample_points) == 0:
        return 0.0
    
    matches = 0
    
    for px, py in sample_points:
        pixel_hsv = img_hsv[py, px]
        pixel_lab = img_lab[py, px]
        
        if color == "red":
            # Check both red ranges
            if (check_hsv_match(pixel_hsv, color_config.red_1) or
                check_hsv_match(pixel_hsv, color_config.red_2)):
                matches += 1
        elif color == "blue":
            if check_hsv_match(pixel_hsv, color_config.blue):
                matches += 1
        elif color == "green":
            if check_hsv_match(pixel_hsv, color_config.green):
                matches += 1
        elif color == "white":
            if check_lab_match(pixel_lab, color_config.white):
                matches += 1
        elif color == "black":
            if check_lab_match(pixel_lab, color_config.black):
                matches += 1
    
    return matches / len(sample_points)


def confirm_color(
    img_hsv: np.ndarray,
    img_lab: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color_hint: str,
    confirm_config: ColorConfirmConfig,
    color_config: ColorThresholdsConfig
) -> ColorConfirmResult:
    """
    Confirm color by sampling annulus around detected circle.
    
    May reassign color if another color matches significantly better.
    
    Args:
        img_hsv: Image in HSV color space
        img_lab: Image in LAB color space
        cx, cy: Detected center
        radius: Detected radius
        color_hint: Expected color from segmentation
        confirm_config: Color confirmation configuration
        color_config: Color threshold configuration
        
    Returns:
        ColorConfirmResult with confirmation status and final color
    """
    h, w = img_hsv.shape[:2]
    
    # Compute annulus radii
    inner_radius = radius * confirm_config.annulus_inner_ratio
    outer_radius = radius * confirm_config.annulus_outer_ratio
    
    # Sample points in annulus
    sample_points = sample_annulus_points(
        cx, cy,
        inner_radius, outer_radius,
        confirm_config.sample_count,
        (h, w)
    )
    
    if len(sample_points) == 0:
        # No valid samples - reject
        return ColorConfirmResult(confirmed=False, color=color_hint, score=0.0)
    
    # Compute score for the hinted color
    hint_score = compute_color_match_score(
        img_hsv, img_lab, sample_points, color_hint, color_config
    )
    
    # Check if hint passes
    if hint_score >= confirm_config.min_match_ratio:
        return ColorConfirmResult(confirmed=True, color=color_hint, score=hint_score)
    
    # Try other colors for potential reassignment
    best_color = color_hint
    best_score = hint_score
    
    for color in VALID_COLORS:
        if color == color_hint:
            continue
        
        score = compute_color_match_score(
            img_hsv, img_lab, sample_points, color, color_config
        )
        
        # Require significantly better score for reassignment
        if score > best_score + 0.1 and score >= confirm_config.min_match_ratio:
            best_score = score
            best_color = color
    
    if best_score >= confirm_config.min_match_ratio:
        return ColorConfirmResult(confirmed=True, color=best_color, score=best_score)
    
    # No good match found
    return ColorConfirmResult(confirmed=False, color=color_hint, score=hint_score)

"""
Stage F: De-duplication and merge.

Merges overlapping detections to avoid duplicates.
"""

import math
from typing import List



def compute_center_distance(det1: CircleDetection, det2: CircleDetection) -> float:
    """Compute Euclidean distance between detection centers."""
    dx = det1.center_x - det2.center_x
    dy = det1.center_y - det2.center_y
    return math.sqrt(dx ** 2 + dy ** 2)


def should_merge(
    det1: CircleDetection,
    det2: CircleDetection,
    config: DedupeConfig
) -> bool:
    """
    Check if two detections should be merged.
    
    Criteria:
    - Same color
    - Centers within threshold distance
    - Radii within threshold difference (if available)
    
    Args:
        det1, det2: Detections to compare
        config: De-duplication configuration
        
    Returns:
        True if detections should be merged
    """
    # Must be same color
    if det1.color != det2.color:
        return False
    
    # Check center distance
    center_dist = compute_center_distance(det1, det2)
    if center_dist > config.merge_center_dist_px:
        return False
    
    # Check radius difference if both have radius info
    r1 = det1.meta.get("radius")
    r2 = det2.meta.get("radius")
    
    if r1 is not None and r2 is not None:
        radius_diff = abs(r1 - r2)
        if radius_diff > config.merge_radius_diff_px:
            return False
    
    return True


def select_best_detection(det1: CircleDetection, det2: CircleDetection) -> CircleDetection:
    """
    Select best detection from two merge candidates.
    
    Preference order:
    1. Higher confidence
    2. Hough > Ellipse > Circularity > RANSAC (when confidence is similar)
    
    Args:
        det1, det2: Detections to choose from
        
    Returns:
        Best detection
    """
    # Method preference scores
    method_scores = {
        "hough": 4,
        "ellipse": 3,
        "circularity": 2,
        "ransac": 1
    }
    
    # If confidence difference is significant, use that
    conf_diff = abs(det1.confidence - det2.confidence)
    if conf_diff > 0.1:
        return det1 if det1.confidence > det2.confidence else det2
    
    # Otherwise use method preference
    m1 = det1.meta.get("method", "")
    m2 = det2.meta.get("method", "")
    
    s1 = method_scores.get(m1, 0)
    s2 = method_scores.get(m2, 0)
    
    if s1 != s2:
        return det1 if s1 > s2 else det2
    
    # Default to higher confidence
    return det1 if det1.confidence >= det2.confidence else det2


def deduplicate_detections(
    detections: List[CircleDetection],
    config: DedupeConfig
) -> List[CircleDetection]:
    """
    Remove duplicate detections by merging overlapping ones.
    
    Uses greedy clustering approach:
    1. Sort by confidence (descending)
    2. For each detection, check against already-kept detections
    3. If overlap found, keep the better one
    4. Otherwise add to kept list
    
    Args:
        detections: List of all detections
        config: De-duplication configuration
        
    Returns:
        De-duplicated list of detections
    """
    if len(detections) <= 1:
        return detections
    
    # Sort by confidence descending
    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    
    kept = []
    
    for det in sorted_dets:
        merged = False
        
        for i, kept_det in enumerate(kept):
            if should_merge(det, kept_det, config):
                # Replace if new one is better
                best = select_best_detection(det, kept_det)
                kept[i] = best
                merged = True
                break
        
        if not merged:
            kept.append(det)
    
    return kept


def merge_detection_lists(
    *detection_lists: List[CircleDetection],
    config: DedupeConfig
) -> List[CircleDetection]:
    """
    Merge multiple detection lists and deduplicate.
    
    Useful when combining results from different geometry paths.
    
    Args:
        detection_lists: Variable number of detection lists
        config: De-duplication configuration
        
    Returns:
        Merged and de-duplicated list
    """
    all_detections = []
    for det_list in detection_lists:
        all_detections.extend(det_list)
    
    return deduplicate_detections(all_detections, config)

"""
Debug and visualization utilities.

Provides:
- Image annotation with detection overlays
- Debug artifact saving
- Intermediate result visualization
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING




# Color mapping for visualization (BGR format)
COLOR_MAP = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "white": (255, 255, 255),
    "black": (0, 0, 0)
}

# Contrasting colors for labels/outlines
LABEL_COLORS = {
    "red": (255, 255, 255),
    "blue": (255, 255, 255),
    "green": (0, 0, 0),
    "white": (0, 0, 0),
    "black": (255, 255, 255)
}


def annotate_image(
    image: np.ndarray,
    detections: List[CircleDetection],
    draw_center: bool = True,
    draw_circle: bool = True,
    draw_label: bool = True,
    line_thickness: int = 2
) -> np.ndarray:
    """
    Annotate image with detection results.
    
    Args:
        image: Input BGR image
        detections: List of circle detections
        draw_center: Whether to draw center point
        draw_circle: Whether to draw circle outline
        draw_label: Whether to draw color label
        line_thickness: Line thickness for drawing
        
    Returns:
        Annotated image copy
    """
    output = image.copy()
    
    for det in detections:
        cx, cy = det.center_x, det.center_y
        color_bgr = COLOR_MAP.get(det.color, (128, 128, 128))
        label_color = LABEL_COLORS.get(det.color, (255, 255, 255))
        
        # Get radius if available
        radius = det.meta.get("radius", 30)
        radius = int(radius)
        
        # Draw circle outline
        if draw_circle:
            cv2.circle(output, (cx, cy), radius, color_bgr, line_thickness)
            # Add white outline for visibility
            cv2.circle(output, (cx, cy), radius + 2, (255, 255, 255), 1)
        
        # Draw center point
        if draw_center:
            cv2.circle(output, (cx, cy), 4, label_color, -1)
            cv2.circle(output, (cx, cy), 6, color_bgr, 2)
        
        # Draw label
        if draw_label:
            label = f"{det.color}"
            if det.confidence > 0:
                label += f" ({det.confidence:.2f})"
            
            # Position label above circle
            label_x = cx - 30
            label_y = cy - radius - 10
            
            # Draw background for label
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                output,
                (label_x - 2, label_y - text_h - 2),
                (label_x + text_w + 2, label_y + 2),
                (0, 0, 0),
                -1
            )
            
            # Draw text
            cv2.putText(
                output,
                label,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
    
    return output


def save_debug_artifacts(
    image: np.ndarray,
    detections: List[CircleDetection],
    detector: "CircleDetector",
    output_dir: Path,
    prefix: str = "debug"
) -> None:
    """
    Save debug artifacts to directory.
    
    Saves:
    - Original image
    - Annotated image
    - Color masks
    - Timings log
    
    Args:
        image: Input image
        detections: Detection results
        detector: Detector instance (for accessing internals)
        output_dir: Output directory path
        prefix: Filename prefix
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save original
    cv2.imwrite(str(output_dir / f"{prefix}_original.png"), image)
    
    # Save annotated
    annotated = annotate_image(image, detections)
    cv2.imwrite(str(output_dir / f"{prefix}_annotated.png"), annotated)
    
    # Save timings
    timings = detector.get_timings()
    if timings:
        with open(output_dir / f"{prefix}_timings.txt", 'w') as f:
            f.write("Circle Detector Timings\n")
            f.write("=" * 40 + "\n")
            for stage, duration in timings.items():
                f.write(f"{stage}: {duration*1000:.2f} ms\n")
    
    # Save detection summary
    with open(output_dir / f"{prefix}_detections.txt", 'w') as f:
        f.write(f"Total detections: {len(detections)}\n")
        f.write("=" * 40 + "\n")
        for i, det in enumerate(detections):
            f.write(f"\nDetection {i+1}:\n")
            f.write(f"  Color: {det.color}\n")
            f.write(f"  Center: ({det.center_x}, {det.center_y})\n")
            f.write(f"  Confidence: {det.confidence:.3f}\n")
            if det.meta:
                f.write(f"  Method: {det.meta.get('method', 'unknown')}\n")
                if 'radius' in det.meta:
                    f.write(f"  Radius: {det.meta['radius']:.1f}\n")


def visualize_masks(
    masks: dict,
    output_dir: Path,
    prefix: str = "mask"
) -> None:
    """
    Save color masks as images.
    
    Args:
        masks: Dictionary of color -> binary mask
        output_dir: Output directory
        prefix: Filename prefix
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for color, mask in masks.items():
        if mask is not None:
            # Create colored visualization
            color_bgr = COLOR_MAP.get(color, (128, 128, 128))
            vis = np.zeros((*mask.shape, 3), dtype=np.uint8)
            vis[mask > 0] = color_bgr
            
            cv2.imwrite(str(output_dir / f"{prefix}_{color}.png"), vis)


def create_detection_overlay(
    image: np.ndarray,
    detections: List[CircleDetection],
    alpha: float = 0.5
) -> np.ndarray:
    """
    Create semi-transparent overlay showing detection regions.
    
    Args:
        image: Input image
        detections: List of detections
        alpha: Overlay transparency
        
    Returns:
        Image with overlay
    """
    overlay = image.copy()
    output = image.copy()
    
    for det in detections:
        cx, cy = det.center_x, det.center_y
        radius = int(det.meta.get("radius", 30))
        color_bgr = COLOR_MAP.get(det.color, (128, 128, 128))
        
        # Draw filled circle on overlay
        cv2.circle(overlay, (cx, cy), radius, color_bgr, -1)
    
    # Blend
    cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
    
    return output

"""
Main detector module.

Provides the public API: detect_circles() and CircleDetector class.
"""

import cv2
import numpy as np
import time
from typing import List, Optional, Dict, Any
from pathlib import Path



class CircleDetector:
    """
    Circle detector class.
    
    Provides object-oriented interface for circle detection with
    configurable pipeline stages.
    """
    
    def __init__(self, config: Optional[DetectorConfig] = None):
        """
        Initialize detector with configuration.
        
        Args:
            config: DetectorConfig instance. If None, uses defaults.
        """
        self.config = config if config is not None else DetectorConfig()
        self._timings: Dict[str, float] = {}
    
    @classmethod
    def from_config_file(cls, config_path: str) -> "CircleDetector":
        """
        Create detector from YAML config file.
        
        Args:
            config_path: Path to YAML configuration file
            
        Returns:
            CircleDetector instance
        """
        config = load_config(config_path)
        return cls(config)
    
    def detect(self, image: np.ndarray) -> List[CircleDetection]:
        """
        Detect circles in an image.
        
        Args:
            image: BGR image (OpenCV format)
            
        Returns:
            List of CircleDetection objects
        """
        self._timings = {}
        start_total = time.perf_counter()
        
        # Stage A: Preprocessing
        start = time.perf_counter()
        preprocessed = preprocess(image, self.config.preprocess)
        self._timings["preprocess"] = time.perf_counter() - start
        
        # Stage B: Color segmentation
        start = time.perf_counter()
        masks = generate_color_masks(
            preprocessed.img_hsv,
            preprocessed.img_lab,
            self.config.thresholds,
            self.config.morph
        )
        self._timings["segmentation"] = time.perf_counter() - start
        
        # Stage C: Candidate extraction
        start = time.perf_counter()
        candidates = extract_candidates(
            preprocessed.img_bgr,
            masks,
            self.config.candidates
        )
        self._timings["candidates"] = time.perf_counter() - start
        
        # Stage D + E: Geometry verification and color confirmation
        start = time.perf_counter()
        detections = []
        
        for candidate in candidates:
            detection = self._process_candidate(
                candidate,
                preprocessed.img_hsv,
                preprocessed.img_lab
            )
            if detection is not None:
                detections.append(detection)
        
        self._timings["geometry"] = time.perf_counter() - start
        
        # Stage F: De-duplication
        start = time.perf_counter()
        detections = deduplicate_detections(detections, self.config.dedupe)
        self._timings["dedupe"] = time.perf_counter() - start
        
        self._timings["total"] = time.perf_counter() - start_total
        
        if self.config.debug.log_timings:
            self._log_timings()
        
        return detections

    def detect_with_trace(self, image: np.ndarray) -> Tuple[List[CircleDetection], Dict[str, Any]]:
        """
        Detect circles and return a step-by-step trace.

        Returns:
            (detections, trace_dict)
        """
        trace: Dict[str, Any] = {
            "preprocess": {},
            "masks": {},
            "candidates": [],
            "detections_before_dedupe": [],
            "detections": [],
            "timings": {},
        }

        self._timings = {}
        start_total = time.perf_counter()

        start = time.perf_counter()
        preprocessed = preprocess(image, self.config.preprocess)
        self._timings["preprocess"] = time.perf_counter() - start
        trace["preprocess"] = {
            "shape": list(image.shape),
            "blur_type": self.config.preprocess.blur_type,
            "use_clahe": self.config.preprocess.use_clahe,
        }

        start = time.perf_counter()
        masks = generate_color_masks(
            preprocessed.img_hsv,
            preprocessed.img_lab,
            self.config.thresholds,
            self.config.morph,
        )
        self._timings["segmentation"] = time.perf_counter() - start
        trace["masks"] = {color: int(np.count_nonzero(mask)) for color, mask in masks.items()}

        start = time.perf_counter()
        candidates = extract_candidates(
            preprocessed.img_bgr,
            masks,
            self.config.candidates,
        )
        self._timings["candidates"] = time.perf_counter() - start

        start = time.perf_counter()
        detections: List[CircleDetection] = []

        for candidate in candidates:
            candidate_trace: Dict[str, Any] = {
                "color_hint": candidate.color_hint,
                "bbox": list(candidate.bbox),
                "area": float(candidate.area),
                "geometry": [],
                "color_confirm": None,
                "decision": None,
            }

            geometry_result: Optional[GeometryResult] = None

            if self.config.hough.enable:
                hough_results = detect_hough_circles(
                    candidate,
                    self.config.hough,
                    self.config.size,
                )
                if hough_results:
                    best_hough = max(hough_results, key=lambda r: r.confidence)
                    candidate_trace["geometry"].append({
                        "method": "hough",
                        "success": True,
                        "count": len(hough_results),
                        "best_confidence": best_hough.confidence,
                    })
                    geometry_result = best_hough
                else:
                    candidate_trace["geometry"].append({"method": "hough", "success": False})
            else:
                candidate_trace["geometry"].append({"method": "hough", "skipped": True})

            if geometry_result is None or not geometry_result.success:
                circ_result = detect_by_circularity(
                    candidate,
                    self.config.geometry,
                    self.config.size,
                )
                candidate_trace["geometry"].append({
                    "method": "circularity",
                    "success": circ_result.success,
                    "confidence": circ_result.confidence,
                    "meta": circ_result.meta,
                })
                if circ_result.success:
                    geometry_result = circ_result
            else:
                candidate_trace["geometry"].append({"method": "circularity", "skipped": True})

            if geometry_result is None or not geometry_result.success:
                ellipse_result = fit_ellipse_to_candidate(
                    candidate,
                    self.config.geometry,
                    self.config.size,
                )
                candidate_trace["geometry"].append({
                    "method": "ellipse",
                    "success": ellipse_result.success,
                    "confidence": ellipse_result.confidence,
                    "meta": ellipse_result.meta,
                })
                if ellipse_result.success:
                    geometry_result = ellipse_result
            else:
                candidate_trace["geometry"].append({"method": "ellipse", "skipped": True})

            if geometry_result is None or not geometry_result.success:
                ransac_result = ransac_circle_fit(
                    candidate,
                    self.config.ransac,
                    self.config.size,
                )
                candidate_trace["geometry"].append({
                    "method": "ransac",
                    "success": ransac_result.success,
                    "confidence": ransac_result.confidence,
                    "meta": ransac_result.meta,
                })
                if ransac_result.success:
                    geometry_result = ransac_result
            else:
                candidate_trace["geometry"].append({"method": "ransac", "skipped": True})

            if geometry_result is None or not geometry_result.success:
                candidate_trace["decision"] = "rejected_geometry"
                trace["candidates"].append(candidate_trace)
                continue

            color_result = confirm_color(
                preprocessed.img_hsv,
                preprocessed.img_lab,
                geometry_result.center_x,
                geometry_result.center_y,
                geometry_result.radius,
                candidate.color_hint,
                self.config.color_confirm,
                self.config.thresholds,
            )
            candidate_trace["color_confirm"] = {
                "confirmed": color_result.confirmed,
                "color": color_result.color,
                "score": color_result.score,
            }

            if not color_result.confirmed:
                candidate_trace["decision"] = "rejected_color"
                trace["candidates"].append(candidate_trace)
                continue

            confidence = self._compute_confidence(
                geometry_result,
                color_result.score,
                geometry_result.radius,
            )

            if confidence < self.config.score.confidence_min:
                candidate_trace["decision"] = "rejected_confidence"
                trace["candidates"].append(candidate_trace)
                continue

            det = CircleDetection(
                color=color_result.color,
                center_x=int(round(geometry_result.center_x)),
                center_y=int(round(geometry_result.center_y)),
                confidence=confidence,
                meta={
                    "method": geometry_result.method,
                    "radius": geometry_result.radius,
                    "color_score": color_result.score,
                    "geometry_meta": geometry_result.meta,
                },
            )
            detections.append(det)
            candidate_trace["decision"] = "accepted"
            trace["candidates"].append(candidate_trace)

        self._timings["geometry"] = time.perf_counter() - start

        trace["detections_before_dedupe"] = [d.to_dict(include_meta=True) for d in detections]

        start = time.perf_counter()
        detections = deduplicate_detections(detections, self.config.dedupe)
        self._timings["dedupe"] = time.perf_counter() - start

        self._timings["total"] = time.perf_counter() - start_total
        trace["timings"] = {k: v for k, v in self._timings.items()}
        trace["detections"] = [d.to_dict(include_meta=True) for d in detections]

        if self.config.debug.log_timings:
            self._log_timings()

        return detections, trace
    
    def _process_candidate(
        self,
        candidate: CandidateRegion,
        img_hsv: np.ndarray,
        img_lab: np.ndarray
    ) -> Optional[CircleDetection]:
        """
        Process a single candidate through geometry verification and color confirmation.
        
        Tries geometry paths in order:
        1. Hough circles (primary)
        2. Contour circularity (fast path)
        3. Ellipse fit (perspective tolerant)
        4. RANSAC circle fit (occlusion tolerant)
        
        Args:
            candidate: Candidate region to process
            img_hsv: Full image in HSV
            img_lab: Full image in LAB
            
        Returns:
            CircleDetection if successful, None otherwise
        """
        geometry_result = None
        
        # Path D0: Hough circles
        if self.config.hough.enable:
            hough_results = detect_hough_circles(
                candidate,
                self.config.hough,
                self.config.size
            )
            if hough_results:
                # Use best Hough result
                geometry_result = max(hough_results, key=lambda r: r.confidence)
        
        # Path D1: Contour circularity
        if geometry_result is None or not geometry_result.success:
            circ_result = detect_by_circularity(
                candidate,
                self.config.geometry,
                self.config.size
            )
            if circ_result.success:
                geometry_result = circ_result
        
        # Path D2: Ellipse fit
        if geometry_result is None or not geometry_result.success:
            ellipse_result = fit_ellipse_to_candidate(
                candidate,
                self.config.geometry,
                self.config.size
            )
            if ellipse_result.success:
                geometry_result = ellipse_result
        
        # Path D3: RANSAC circle fit
        if geometry_result is None or not geometry_result.success:
            ransac_result = ransac_circle_fit(
                candidate,
                self.config.ransac,
                self.config.size
            )
            if ransac_result.success:
                geometry_result = ransac_result
        
        # No geometry passed
        if geometry_result is None or not geometry_result.success:
            return None
        
        # Stage E: Color confirmation
        color_result = confirm_color(
            img_hsv,
            img_lab,
            geometry_result.center_x,
            geometry_result.center_y,
            geometry_result.radius,
            candidate.color_hint,
            self.config.color_confirm,
            self.config.thresholds
        )
        
        if not color_result.confirmed:
            return None
        
        # Compute final confidence
        confidence = self._compute_confidence(
            geometry_result,
            color_result.score,
            geometry_result.radius
        )
        
        # Check minimum confidence
        if confidence < self.config.score.confidence_min:
            return None
        
        return CircleDetection(
            color=color_result.color,
            center_x=int(round(geometry_result.center_x)),
            center_y=int(round(geometry_result.center_y)),
            confidence=confidence,
            meta={
                "method": geometry_result.method,
                "radius": geometry_result.radius,
                "color_score": color_result.score,
                "geometry_meta": geometry_result.meta
            }
        )
    
    def _compute_confidence(
        self,
        geometry_result: GeometryResult,
        color_score: float,
        radius: float
    ) -> float:
        """
        Compute combined confidence score.
        
        Args:
            geometry_result: Result from geometry verification
            color_score: Score from color confirmation
            radius: Detected radius
            
        Returns:
            Combined confidence in [0, 1]
        """
        weights = self.config.score
        
        # Shape score from geometry
        shape_score = geometry_result.confidence
        
        # Support score (use geometry confidence as proxy)
        support_score = geometry_result.confidence
        
        # Size score - higher for mid-range radii
        min_r = self.config.size.min_radius_px
        max_r = self.config.size.max_radius_px
        mid_r = (min_r + max_r) / 2
        range_r = (max_r - min_r) / 2
        
        if range_r > 0:
            size_score = 1.0 - abs(radius - mid_r) / range_r
            size_score = max(0.0, min(1.0, size_score))
        else:
            size_score = 1.0
        
        # Weighted combination
        confidence = (
            weights.weight_color * color_score +
            weights.weight_shape * shape_score +
            weights.weight_support * support_score +
            weights.weight_size * size_score
        )
        
        return max(0.0, min(1.0, confidence))
    
    def _log_timings(self):
        """Log timing information."""
        print("Circle Detector Timings:")
        for stage, duration in self._timings.items():
            print(f"  {stage}: {duration*1000:.2f} ms")
    
    def get_timings(self) -> Dict[str, float]:
        """
        Get timing information from last detection.
        
        Returns:
            Dictionary of stage -> duration in seconds
        """
        return self._timings.copy()


def detect_circles(
    image: np.ndarray,
    config: Optional[DetectorConfig] = None
) -> List[Dict[str, Any]]:
    """
    Detect circles in an image.
    
    Main public API function.
    
    Args:
        image: BGR image (OpenCV format) or path to image file
        config: DetectorConfig instance. If None, uses defaults.
        
    Returns:
        List of detections in output format:
        [{"color": str, "center_px": {"x": int, "y": int}}, ...]
    """
    # Handle string path
    if isinstance(image, str):
        image = cv2.imread(image)
        if image is None:
            raise ValueError(f"Could not load image from path: {image}")
    
    # Create detector and run
    detector = CircleDetector(config)
    detections = detector.detect(image)
    
    # Convert to output format
    return [det.to_dict(include_meta=False) for det in detections]


def detect_circles_with_meta(
    image: np.ndarray,
    config: Optional[DetectorConfig] = None
) -> List[Dict[str, Any]]:
    """
    Detect circles with metadata included.
    
    Same as detect_circles but includes confidence and meta fields.
    
    Args:
        image: BGR image (OpenCV format)
        config: DetectorConfig instance
        
    Returns:
        List of detections with metadata
    """
    if isinstance(image, str):
        image = cv2.imread(image)
        if image is None:
            raise ValueError(f"Could not load image from path: {image}")
    
    detector = CircleDetector(config)
    detections = detector.detect(image)
    
    return [det.to_dict(include_meta=True) for det in detections]

