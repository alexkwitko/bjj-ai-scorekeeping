"""
IBJJF No-Gi Fighter Identification System
Handles ankle band detection for no-gi competitions
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional
import mediapipe as mp

class NoGiFighterIdentification:
    """
    IBJJF No-Gi fighter identification system based on ankle bands:
    
    1. One fighter wears green/yellow ankle band
    2. Referee wears matching green/yellow wristband on right wrist  
    3. Fighter with ankle band = Referee's right hand scoring
    4. Fighter without ankle band = Referee's left hand scoring
    """
    
    def __init__(self, ankle_band_leg='left'):
        """
        Initialize No-Gi identification system
        
        Args:
            ankle_band_leg: 'left' or 'right' - which leg to check for ankle band
        """
        # Initialize MediaPipe for pose detection
        try:
            self.pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5
            )
            self.pose_available = True
        except Exception as e:
            print(f"Warning: MediaPipe pose not available: {e}")
            self.pose_available = False
        
        # Green/yellow ankle band detection
        self.green_yellow_range = {
            'lower': np.array([35, 100, 100]),  # HSV for green-yellow
            'upper': np.array([85, 255, 255])
        }
        
        # Configuration
        self.ankle_band_leg = ankle_band_leg  # 'left' or 'right'
        
        # Current match state
        self.fighter_left = {
            'has_ankle_band': False,
            'name': 'Fighter 1',
            'uniform_color': None
        }
        
        self.fighter_right = {
            'has_ankle_band': False, 
            'name': 'Fighter 2',
            'uniform_color': None
        }
        
        self.referee_bracelet_detected = False
        self.setup_complete = False
    
    def detect_ankle_bands(self, frame) -> Dict[str, bool]:
        """
        Detect green/yellow ankle bands on fighters
        Returns: {'left_fighter': bool, 'right_fighter': bool}
        """
        if not self.pose_available:
            return {'left_fighter': False, 'right_fighter': False}
        
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return {'left_fighter': False, 'right_fighter': False}
            
            landmarks = results.pose_landmarks.landmark
            h, w = frame.shape[:2]
            
            # Get ankle landmarks based on configuration
            if self.ankle_band_leg == 'left':
                # Check left ankle landmarks
                left_ankle = (
                    int(landmarks[mp.solutions.pose.PoseLandmark.LEFT_ANKLE].x * w),
                    int(landmarks[mp.solutions.pose.PoseLandmark.LEFT_ANKLE].y * h)
                )
                right_ankle = left_ankle  # Both fighters would wear on same leg
            else:
                # Check right ankle landmarks
                right_ankle_landmark = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_ANKLE]
                left_ankle = (
                    int(right_ankle_landmark.x * w),
                    int(right_ankle_landmark.y * h)
                )
                right_ankle = left_ankle  # Both fighters would wear on same leg
            
            # For no-gi, we need to identify which fighter is on left vs right of screen
            # This is more challenging than gi since we can't use belt positions
            h_frame, w_frame = frame.shape[:2]
            
            # Assume left fighter is in left half, right fighter in right half
            left_region = frame[:, :w_frame//2]
            right_region = frame[:, w_frame//2:]
            
            left_ankle_band = self._detect_ankle_band_in_region(left_region)
            right_ankle_band = self._detect_ankle_band_in_region(right_region)
            
            return {
                'left_fighter': left_ankle_band,
                'right_fighter': right_ankle_band
            }
            
        except Exception as e:
            print(f"Error detecting ankle bands: {e}")
            return {'left_fighter': False, 'right_fighter': False}
    
    def _detect_ankle_band_in_region(self, region) -> bool:
        """Detect ankle band in a region of the frame"""
        # Focus on lower portion of region (where ankles would be)
        h, w = region.shape[:2]
        ankle_region = region[int(h*0.7):, :]  # Bottom 30% of region
        
        if ankle_region.size == 0:
            return False
        
        hsv = cv2.cvtColor(ankle_region, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,
                          self.green_yellow_range['lower'],
                          self.green_yellow_range['upper'])
        
        band_pixels = cv2.countNonZero(mask)
        total_pixels = ankle_region.shape[0] * ankle_region.shape[1]
        
        # Ankle band should cover at least 0.5% of ankle region
        return (band_pixels / total_pixels) > 0.005
    
    def detect_uniform_colors(self, frame) -> Dict[str, str]:
        """
        Detect uniform colors for no-gi (rashguards, shorts)
        Returns: {'left': color, 'right': color}
        """
        h, w = frame.shape[:2]
        
        # Define regions for left and right fighters (upper body for rashguards)
        left_region = frame[:h//2, :w//2]    # Top-left quadrant
        right_region = frame[:h//2, w//2:]   # Top-right quadrant
        
        left_color = self._detect_dominant_uniform_color(left_region)
        right_color = self._detect_dominant_uniform_color(right_region)
        
        return {
            'left': left_color,
            'right': right_color
        }
    
    def _detect_dominant_uniform_color(self, region) -> Optional[str]:
        """Detect dominant uniform color in region"""
        # Convert to HSV
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        # Color ranges for common no-gi uniform colors
        color_ranges = {
            'black': {'lower': np.array([0, 0, 0]), 'upper': np.array([180, 255, 50])},
            'white': {'lower': np.array([0, 0, 200]), 'upper': np.array([180, 30, 255])},
            'blue': {'lower': np.array([100, 100, 100]), 'upper': np.array([130, 255, 255])},
            'red': {'lower': np.array([0, 100, 100]), 'upper': np.array([10, 255, 255])},
            'green': {'lower': np.array([40, 100, 100]), 'upper': np.array([80, 255, 255])},
        }
        
        color_scores = {}
        for color_name, color_range in color_ranges.items():
            mask = cv2.inRange(hsv, color_range['lower'], color_range['upper'])
            score = cv2.countNonZero(mask)
            color_scores[color_name] = score
        
        # Return color with highest score, or None if all scores are too low
        max_color = max(color_scores.items(), key=lambda x: x[1])
        return max_color[0] if max_color[1] > 500 else None
    
    def detect_referee_bracelet(self, frame) -> bool:
        """
        Detect green/yellow referee bracelet on right wrist
        (Same as gi system)
        """
        if not self.pose_available:
            return False
        
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return False
            
            # Get right wrist landmark
            landmarks = results.pose_landmarks.landmark
            h, w = frame.shape[:2]
            
            right_wrist = (
                int(landmarks[mp.solutions.pose.PoseLandmark.RIGHT_WRIST].x * w),
                int(landmarks[mp.solutions.pose.PoseLandmark.RIGHT_WRIST].y * h)
            )
            
            # Check for green/yellow bracelet around right wrist
            return self._detect_bracelet_at_position(frame, right_wrist)
            
        except Exception as e:
            print(f"Error detecting referee bracelet: {e}")
            return False
    
    def _detect_bracelet_at_position(self, frame, wrist_pos) -> bool:
        """Detect green/yellow bracelet at wrist position"""
        x, y = wrist_pos
        h, w = frame.shape[:2]
        
        # Define region around wrist
        roi_size = 40
        x1, y1 = max(0, x - roi_size), max(0, y - roi_size)
        x2, y2 = min(w, x + roi_size), min(h, y + roi_size)
        
        if x2 <= x1 or y2 <= y1:
            return False
        
        roi = frame[y1:y2, x1:x2]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        mask = cv2.inRange(hsv_roi,
                          self.green_yellow_range['lower'],
                          self.green_yellow_range['upper'])
        
        bracelet_pixels = cv2.countNonZero(mask)
        total_pixels = roi.shape[0] * roi.shape[1]
        
        # Bracelet should cover at least 5% of wrist region
        return (bracelet_pixels / total_pixels) > 0.05
    
    def determine_fighter_assignments(self, frame) -> Dict:
        """
        Main function to determine fighter assignments for no-gi based on IBJJF rules
        """
        # Detect ankle bands
        ankle_detection = self.detect_ankle_bands(frame)
        
        # Detect uniform colors
        uniform_colors = self.detect_uniform_colors(frame)
        
        # Detect referee bracelet
        referee_bracelet = self.detect_referee_bracelet(frame)
        
        # Apply IBJJF no-gi rules
        assignments = self._apply_nogi_rules(ankle_detection, uniform_colors, referee_bracelet)
        
        # Update internal state
        self.fighter_left.update(assignments['left'])
        self.fighter_right.update(assignments['right'])
        self.referee_bracelet_detected = referee_bracelet
        self.setup_complete = True
        
        return {
            'left': assignments['left'],
            'right': assignments['right'],
            'referee_bracelet': referee_bracelet,
            'competition_format': 'no-gi',
            'ankle_band_leg': self.ankle_band_leg,
            'scoring_assignments': {
                'referee_left_hand': assignments['left']['name'],
                'referee_right_hand': assignments['right']['name']
            }
        }
    
    def _apply_nogi_rules(self, ankle_detection, uniform_colors, referee_bracelet) -> Dict:
        """
        Apply IBJJF no-gi rules:
        - Fighter with ankle band = Referee's RIGHT hand
        - Fighter without ankle band = Referee's LEFT hand
        """
        left_ankle_band = ankle_detection['left_fighter']
        right_ankle_band = ankle_detection['right_fighter']
        left_uniform = uniform_colors['left']
        right_uniform = uniform_colors['right']
        
        if left_ankle_band and not right_ankle_band:
            # Left fighter has ankle band = goes to referee's RIGHT
            return {
                'left': {
                    'name': 'Fighter 2',
                    'has_ankle_band': False,
                    'uniform_color': right_uniform,
                    'referee_side': 'left',
                    'scoring_rule': 'No ankle band (referee left hand)'
                },
                'right': {
                    'name': 'Fighter 1',
                    'has_ankle_band': True,
                    'uniform_color': left_uniform,
                    'referee_side': 'right',
                    'scoring_rule': f'Ankle band on {self.ankle_band_leg} leg (referee right hand)'
                }
            }
        elif right_ankle_band and not left_ankle_band:
            # Right fighter has ankle band = goes to referee's RIGHT
            return {
                'left': {
                    'name': 'Fighter 1',
                    'has_ankle_band': False,
                    'uniform_color': left_uniform,
                    'referee_side': 'left', 
                    'scoring_rule': 'No ankle band (referee left hand)'
                },
                'right': {
                    'name': 'Fighter 2',
                    'has_ankle_band': True,
                    'uniform_color': right_uniform,
                    'referee_side': 'right',
                    'scoring_rule': f'Ankle band on {self.ankle_band_leg} leg (referee right hand)'
                }
            }
        else:
            # Default assignment when ankle band detection is unclear
            return {
                'left': {
                    'name': 'Fighter 1',
                    'has_ankle_band': False,
                    'uniform_color': left_uniform,
                    'referee_side': 'left',
                    'scoring_rule': 'Default left assignment (no ankle band detected)'
                },
                'right': {
                    'name': 'Fighter 2', 
                    'has_ankle_band': False,
                    'uniform_color': right_uniform,
                    'referee_side': 'right',
                    'scoring_rule': 'Default right assignment (no ankle band detected)'
                }
            }
    
    def get_current_assignments(self) -> Dict:
        """Get current no-gi fighter assignments"""
        if not self.setup_complete:
            return {
                'setup_complete': False,
                'competition_format': 'no-gi',
                'message': 'No-gi fighter identification not yet complete'
            }
        
        return {
            'setup_complete': True,
            'competition_format': 'no-gi',
            'ankle_band_leg': self.ankle_band_leg,
            'left': self.fighter_left,
            'right': self.fighter_right,
            'referee_bracelet_detected': self.referee_bracelet_detected,
            'scoring_map': {
                'referee_left_hand_scores_for': self.fighter_left['name'],
                'referee_right_hand_scores_for': self.fighter_right['name']
            }
        }
    
    def set_ankle_band_leg(self, leg: str):
        """
        Configure which leg to check for ankle band
        
        Args:
            leg: 'left' or 'right'
        """
        if leg in ['left', 'right']:
            self.ankle_band_leg = leg
            # Reset setup to re-detect with new configuration
            self.setup_complete = False
        else:
            raise ValueError("Ankle band leg must be 'left' or 'right'")