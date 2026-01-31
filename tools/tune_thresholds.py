#!/usr/bin/env python3
"""
Interactive threshold tuning tool.

Uses OpenCV trackbars to adjust color thresholds in real-time.
Press 's' to save current settings to YAML.
Press 'q' to quit.

Usage:
    python tune_thresholds.py --image path/to/sample.jpg
    python tune_thresholds.py --image path/to/sample.jpg --config config/circle_detector.yaml
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import yaml

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from circle_detector import load_config, save_config, DetectorConfig


class ThresholdTuner:
    """Interactive threshold tuning with trackbars."""
    
    def __init__(self, image_path: str, config_path: str = None):
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        self.config = load_config(config_path)
        self.current_color = "red"
        
        # Convert image to different color spaces
        self.img_hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        self.img_lab = cv2.cvtColor(self.image, cv2.COLOR_BGR2LAB)
        
        # Window names
        self.win_main = "Threshold Tuner"
        self.win_trackbars = "Controls"
        
        # Trackbar values
        self.hsv_values = {
            "red_1": [0, 10, 100, 255, 50, 255],
            "red_2": [160, 180, 100, 255, 50, 255],
            "blue": [100, 130, 100, 255, 50, 255],
            "green": [35, 85, 50, 255, 50, 255],
        }
        self.lab_values = {
            "white": [200, 255, 30],
            "black": [0, 50, 40],
        }
        
        # Load from config
        self._load_from_config()
    
    def _load_from_config(self):
        """Load current threshold values from config."""
        t = self.config.thresholds
        
        self.hsv_values["red_1"] = [
            t.red_1.h_min, t.red_1.h_max,
            t.red_1.s_min, t.red_1.s_max,
            t.red_1.v_min, t.red_1.v_max
        ]
        self.hsv_values["red_2"] = [
            t.red_2.h_min, t.red_2.h_max,
            t.red_2.s_min, t.red_2.s_max,
            t.red_2.v_min, t.red_2.v_max
        ]
        self.hsv_values["blue"] = [
            t.blue.h_min, t.blue.h_max,
            t.blue.s_min, t.blue.s_max,
            t.blue.v_min, t.blue.v_max
        ]
        self.hsv_values["green"] = [
            t.green.h_min, t.green.h_max,
            t.green.s_min, t.green.s_max,
            t.green.v_min, t.green.v_max
        ]
        
        self.lab_values["white"] = [
            t.white.l_min, t.white.l_max, int(t.white.chroma_max)
        ]
        self.lab_values["black"] = [
            t.black.l_min, t.black.l_max, int(t.black.chroma_max)
        ]
    
    def _save_to_config(self):
        """Save current values to config."""
        t = self.config.thresholds
        
        t.red_1.h_min, t.red_1.h_max = self.hsv_values["red_1"][:2]
        t.red_1.s_min, t.red_1.s_max = self.hsv_values["red_1"][2:4]
        t.red_1.v_min, t.red_1.v_max = self.hsv_values["red_1"][4:6]
        
        t.red_2.h_min, t.red_2.h_max = self.hsv_values["red_2"][:2]
        t.red_2.s_min, t.red_2.s_max = self.hsv_values["red_2"][2:4]
        t.red_2.v_min, t.red_2.v_max = self.hsv_values["red_2"][4:6]
        
        t.blue.h_min, t.blue.h_max = self.hsv_values["blue"][:2]
        t.blue.s_min, t.blue.s_max = self.hsv_values["blue"][2:4]
        t.blue.v_min, t.blue.v_max = self.hsv_values["blue"][4:6]
        
        t.green.h_min, t.green.h_max = self.hsv_values["green"][:2]
        t.green.s_min, t.green.s_max = self.hsv_values["green"][2:4]
        t.green.v_min, t.green.v_max = self.hsv_values["green"][4:6]
        
        t.white.l_min, t.white.l_max = self.lab_values["white"][:2]
        t.white.chroma_max = float(self.lab_values["white"][2])
        
        t.black.l_min, t.black.l_max = self.lab_values["black"][:2]
        t.black.chroma_max = float(self.lab_values["black"][2])
    
    def _create_hsv_trackbars(self, color_key: str):
        """Create HSV trackbars for a color."""
        vals = self.hsv_values[color_key]
        
        cv2.createTrackbar("H Min", self.win_trackbars, vals[0], 180, lambda x: None)
        cv2.createTrackbar("H Max", self.win_trackbars, vals[1], 180, lambda x: None)
        cv2.createTrackbar("S Min", self.win_trackbars, vals[2], 255, lambda x: None)
        cv2.createTrackbar("S Max", self.win_trackbars, vals[3], 255, lambda x: None)
        cv2.createTrackbar("V Min", self.win_trackbars, vals[4], 255, lambda x: None)
        cv2.createTrackbar("V Max", self.win_trackbars, vals[5], 255, lambda x: None)
    
    def _create_lab_trackbars(self, color_key: str):
        """Create LAB trackbars for a color."""
        vals = self.lab_values[color_key]
        
        cv2.createTrackbar("L Min", self.win_trackbars, vals[0], 255, lambda x: None)
        cv2.createTrackbar("L Max", self.win_trackbars, vals[1], 255, lambda x: None)
        cv2.createTrackbar("Chroma Max", self.win_trackbars, vals[2], 128, lambda x: None)
    
    def _read_hsv_trackbars(self, color_key: str):
        """Read HSV trackbar values."""
        self.hsv_values[color_key] = [
            cv2.getTrackbarPos("H Min", self.win_trackbars),
            cv2.getTrackbarPos("H Max", self.win_trackbars),
            cv2.getTrackbarPos("S Min", self.win_trackbars),
            cv2.getTrackbarPos("S Max", self.win_trackbars),
            cv2.getTrackbarPos("V Min", self.win_trackbars),
            cv2.getTrackbarPos("V Max", self.win_trackbars),
        ]
    
    def _read_lab_trackbars(self, color_key: str):
        """Read LAB trackbar values."""
        self.lab_values[color_key] = [
            cv2.getTrackbarPos("L Min", self.win_trackbars),
            cv2.getTrackbarPos("L Max", self.win_trackbars),
            cv2.getTrackbarPos("Chroma Max", self.win_trackbars),
        ]
    
    def _compute_mask_hsv(self, color_key: str) -> np.ndarray:
        """Compute HSV mask for color."""
        vals = self.hsv_values[color_key]
        lower = np.array([vals[0], vals[2], vals[4]])
        upper = np.array([vals[1], vals[3], vals[5]])
        return cv2.inRange(self.img_hsv, lower, upper)
    
    def _compute_mask_lab(self, color_key: str) -> np.ndarray:
        """Compute LAB mask for color."""
        vals = self.lab_values[color_key]
        l_min, l_max, chroma_max = vals
        
        l_channel = self.img_lab[:, :, 0].astype(np.float32)
        a_channel = self.img_lab[:, :, 1].astype(np.float32)
        b_channel = self.img_lab[:, :, 2].astype(np.float32)
        
        chroma = np.sqrt((a_channel - 128) ** 2 + (b_channel - 128) ** 2)
        
        l_mask = (l_channel >= l_min) & (l_channel <= l_max)
        chroma_mask = chroma <= chroma_max
        
        return ((l_mask & chroma_mask) * 255).astype(np.uint8)
    
    def run(self):
        """Run the tuning interface."""
        cv2.namedWindow(self.win_main, cv2.WINDOW_NORMAL)
        cv2.namedWindow(self.win_trackbars, cv2.WINDOW_NORMAL)
        
        colors = ["red_1", "red_2", "blue", "green", "white", "black"]
        color_idx = 0
        
        # Create initial trackbars
        self._setup_color(colors[color_idx])
        
        print("\nThreshold Tuner Controls:")
        print("  'n' - Next color")
        print("  'p' - Previous color")
        print("  's' - Save config")
        print("  'q' - Quit")
        print(f"\nCurrent color: {colors[color_idx]}")
        
        while True:
            # Read current trackbar values
            if colors[color_idx] in self.hsv_values:
                self._read_hsv_trackbars(colors[color_idx])
                mask = self._compute_mask_hsv(colors[color_idx])
            else:
                self._read_lab_trackbars(colors[color_idx])
                mask = self._compute_mask_lab(colors[color_idx])
            
            # Create visualization
            mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            masked_img = cv2.bitwise_and(self.image, mask_colored)
            
            # Stack original, mask, and masked
            h, w = self.image.shape[:2]
            scale = min(1.0, 800 / w)
            
            row1 = np.hstack([self.image, mask_colored])
            row2 = np.hstack([masked_img, np.zeros_like(self.image)])
            
            display = np.vstack([row1, row2])
            display = cv2.resize(display, None, fx=scale*0.5, fy=scale*0.5)
            
            # Add text
            cv2.putText(display, f"Color: {colors[color_idx]}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow(self.win_main, display)
            
            key = cv2.waitKey(50) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('n'):
                color_idx = (color_idx + 1) % len(colors)
                cv2.destroyWindow(self.win_trackbars)
                cv2.namedWindow(self.win_trackbars, cv2.WINDOW_NORMAL)
                self._setup_color(colors[color_idx])
                print(f"Current color: {colors[color_idx]}")
            elif key == ord('p'):
                color_idx = (color_idx - 1) % len(colors)
                cv2.destroyWindow(self.win_trackbars)
                cv2.namedWindow(self.win_trackbars, cv2.WINDOW_NORMAL)
                self._setup_color(colors[color_idx])
                print(f"Current color: {colors[color_idx]}")
            elif key == ord('s'):
                self._save_to_config()
                output_path = "tuned_config.yaml"
                save_config(self.config, output_path)
                print(f"Config saved to: {output_path}")
        
        cv2.destroyAllWindows()
    
    def _setup_color(self, color_key: str):
        """Setup trackbars for a color."""
        if color_key in self.hsv_values:
            self._create_hsv_trackbars(color_key)
        else:
            self._create_lab_trackbars(color_key)


def main():
    parser = argparse.ArgumentParser(description="Interactive threshold tuning tool")
    parser.add_argument("--image", "-i", required=True, help="Path to sample image")
    parser.add_argument("--config", "-c", help="Path to initial config YAML")
    
    args = parser.parse_args()
    
    tuner = ThresholdTuner(args.image, args.config)
    tuner.run()


if __name__ == "__main__":
    main()
