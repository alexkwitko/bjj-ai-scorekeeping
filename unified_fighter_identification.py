"""
Unified IBJJF Fighter Identification System
Handles both Gi and No-Gi competitions with automatic detection
"""

from ibjjf_fighter_identification import IBJJFFighterIdentification
from nogi_fighter_identification import NoGiFighterIdentification
import cv2
import numpy as np
from typing import Dict, Optional

class UnifiedFighterIdentification:
    """
    Unified system that automatically detects competition format (Gi vs No-Gi)
    and applies appropriate identification rules
    """
    
    def __init__(self, default_format='auto', ankle_band_leg='left'):
        """
        Initialize unified identification system
        
        Args:
            default_format: 'gi', 'no-gi', or 'auto' for automatic detection
            ankle_band_leg: 'left' or 'right' for no-gi ankle band detection
        """
        self.gi_system = IBJJFFighterIdentification()
        self.nogi_system = NoGiFighterIdentification(ankle_band_leg=ankle_band_leg)
        
        self.default_format = default_format
        self.detected_format = None
        self.current_system = None
        
        # Format detection parameters
        self.gi_confidence_threshold = 0.1  # Minimum gi detection confidence
        self.format_detection_frames = 0
        self.format_locked = False
        
    def detect_competition_format(self, frame) -> str:
        """
        Automatically detect if this is a Gi or No-Gi competition
        
        Args:
            frame: Video frame to analyze
            
        Returns:
            'gi' or 'no-gi'
        """
        # Look for gi-specific features
        gi_indicators = self._detect_gi_indicators(frame)
        
        # Look for no-gi specific features  
        nogi_indicators = self._detect_nogi_indicators(frame)
        
        if gi_indicators > nogi_indicators:
            return 'gi'
        elif nogi_indicators > gi_indicators:
            return 'no-gi'
        else:
            # Default to gi if unclear
            return 'gi'
    
    def _detect_gi_indicators(self, frame) -> float:
        """
        Detect indicators that this is a gi competition
        Returns confidence score (0-1)
        """
        indicators = 0.0
        
        # Check for gi lapels/collars (structured fabric patterns)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Gi's have more structured edges (lapels, sleeves, etc.)
        edge_density = np.sum(edges > 0) / (frame.shape[0] * frame.shape[1])
        if edge_density > 0.05:  # Threshold for structured clothing
            indicators += 0.3
        
        # Check for belt-like horizontal features in waist area
        h, w = frame.shape[:2]
        waist_region = frame[h//3:2*h//3, :]
        
        # Look for horizontal lines (belts)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        horizontal_lines = cv2.morphologyEx(cv2.cvtColor(waist_region, cv2.COLOR_BGR2GRAY), 
                                          cv2.MORPH_OPEN, horizontal_kernel)
        
        if np.sum(horizontal_lines > 0) > 100:
            indicators += 0.4
        
        # Check for white clothing (common gi color)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 30, 255]))
        white_ratio = np.sum(white_mask > 0) / (frame.shape[0] * frame.shape[1])
        
        if white_ratio > 0.3:  # Significant white clothing
            indicators += 0.3
        
        return min(indicators, 1.0)
    
    def _detect_nogi_indicators(self, frame) -> float:
        """
        Detect indicators that this is a no-gi competition
        Returns confidence score (0-1)
        """
        indicators = 0.0
        
        # Check for skin exposure (no-gi shows more skin)
        skin_mask = self._detect_skin(frame)
        skin_ratio = np.sum(skin_mask > 0) / (frame.shape[0] * frame.shape[1])
        
        if skin_ratio > 0.15:  # More skin visible than typical gi
            indicators += 0.4
        
        # Check for tight-fitting clothing patterns (rashguards)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Look for bright colors common in rashguards
        bright_colors = 0
        color_ranges = [
            (np.array([0, 100, 100]), np.array([10, 255, 255])),    # Red
            (np.array([100, 100, 100]), np.array([130, 255, 255])), # Blue  
            (np.array([40, 100, 100]), np.array([80, 255, 255])),   # Green
        ]
        
        for lower, upper in color_ranges:
            mask = cv2.inRange(hsv, lower, upper)
            if np.sum(mask > 0) > 1000:
                bright_colors += 1
        
        if bright_colors >= 1:
            indicators += 0.3
        
        # Check for shorts (lower body clothing different from upper)
        h = frame.shape[0]
        upper_body = frame[:h//2, :]
        lower_body = frame[h//2:, :]
        
        upper_colors = self._get_dominant_colors(upper_body)
        lower_colors = self._get_dominant_colors(lower_body)
        
        # If upper and lower body have different dominant colors (rashguard + shorts)
        if upper_colors != lower_colors:
            indicators += 0.3
        
        return min(indicators, 1.0)
    
    def _detect_skin(self, frame) -> np.ndarray:
        """Simple skin detection"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Skin color range in HSV
        lower_skin = np.array([0, 20, 70])
        upper_skin = np.array([20, 255, 255])
        
        return cv2.inRange(hsv, lower_skin, upper_skin)
    
    def _get_dominant_colors(self, region) -> str:
        """Get dominant color family in region"""
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        # Check for major color families
        color_scores = {
            'white': np.sum(cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 30, 255]))),
            'black': np.sum(cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 50]))),
            'blue': np.sum(cv2.inRange(hsv, np.array([100, 50, 50]), np.array([130, 255, 255]))),
            'red': np.sum(cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))),
        }
        
        return max(color_scores.items(), key=lambda x: x[1])[0]
    
    def determine_fighter_assignments(self, frame) -> Dict:
        """
        Main function to determine fighter assignments with automatic format detection
        """
        # Auto-detect format if not locked
        if not self.format_locked and self.default_format == 'auto':
            detected = self.detect_competition_format(frame)
            
            # Lock format after a few consistent detections
            if self.detected_format == detected:
                self.format_detection_frames += 1
                if self.format_detection_frames >= 5:  # 5 consistent frames
                    self.format_locked = True
                    print(f"Competition format locked: {detected}")
            else:
                self.detected_format = detected
                self.format_detection_frames = 1
        
        # Determine which system to use
        if self.default_format == 'auto':
            current_format = self.detected_format or 'gi'
        else:
            current_format = self.default_format
        
        # Use appropriate identification system
        if current_format == 'gi':
            self.current_system = self.gi_system
            result = self.gi_system.determine_fighter_assignments(frame)
        else:
            self.current_system = self.nogi_system  
            result = self.nogi_system.determine_fighter_assignments(frame)
        
        # Add format information to result
        result['competition_format'] = current_format
        result['format_locked'] = self.format_locked
        
        return result
    
    def get_current_assignments(self) -> Dict:
        """Get current fighter assignments from active system"""
        if self.current_system:
            result = self.current_system.get_current_assignments()
            result['competition_format'] = self.detected_format or self.default_format
            result['format_locked'] = self.format_locked
            return result
        else:
            return {
                'setup_complete': False,
                'competition_format': 'unknown',
                'message': 'Competition format not yet detected'
            }
    
    def set_format(self, format_type: str):
        """
        Manually set competition format
        
        Args:
            format_type: 'gi', 'no-gi', or 'auto'
        """
        if format_type in ['gi', 'no-gi', 'auto']:
            self.default_format = format_type
            self.format_locked = (format_type != 'auto')
            self.detected_format = format_type if format_type != 'auto' else None
            print(f"Competition format set to: {format_type}")
        else:
            raise ValueError("Format must be 'gi', 'no-gi', or 'auto'")
    
    def set_ankle_band_leg(self, leg: str):
        """Configure ankle band leg for no-gi competitions"""
        self.nogi_system.set_ankle_band_leg(leg)
    
    def reset(self):
        """Reset both identification systems"""
        self.gi_system = IBJJFFighterIdentification()
        self.nogi_system = NoGiFighterIdentification(ankle_band_leg=self.nogi_system.ankle_band_leg)
        self.detected_format = None
        self.current_system = None
        self.format_detection_frames = 0
        self.format_locked = False
        
        if self.default_format != 'auto':
            self.format_locked = True
            self.detected_format = self.default_format