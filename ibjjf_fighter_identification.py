"""
IBJJF Fighter Identification System
Handles all scenarios for fighter identification based on gi colors and belt assignments
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional, List
import mediapipe as mp

class IBJJFFighterIdentification:
    """
    Complete IBJJF fighter identification system following official rules:
    
    1. Different Gi Colors:
       - White Gi = Left side (referee's left hand)
       - Blue Gi = Right side (referee's right hand)
       - Black Gi = Wildcard (takes opposite position of opponent)
    
    2. Same Gi Colors:
       - First fighter called gets green/yellow belt = Right side
       - Second fighter = Left side
    
    3. Referee Bracelet:
       - Green/yellow striped bracelet on RIGHT wrist
       - Indicates fighter on referee's right side
    """
    
    def __init__(self):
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
        
        # Color ranges for gi detection (HSV)
        self.color_ranges = {
            'white': {
                'lower': np.array([0, 0, 200]),      # High value, low saturation
                'upper': np.array([180, 30, 255])
            },
            'blue': {
                'lower': np.array([100, 100, 100]),  # Blue hue range
                'upper': np.array([130, 255, 255])
            },
            'black': {
                'lower': np.array([0, 0, 0]),        # Low value
                'upper': np.array([180, 255, 50])
            }
        }
        
        # More specific color ranges for green/yellow belt and bracelet
        self.yellow_range = {
            'lower': np.array([20, 100, 100]),
            'upper': np.array([30, 255, 255])
        }
        
        self.green_range = {
            'lower': np.array([40, 100, 100]),
            'upper': np.array([80, 255, 255])
        }
        
        # Calibration system
        self.color_calibration = {
            'enabled': False,
            'calibration_data': {},
            'ambient_light_compensation': True
        }
        
        # Temporal consistency tracking
        self.bracelet_history = []
        self.belt_history = {'left': [], 'right': []}
        self.history_size = 10
        
        # Current match state with confidence tracking
        self.fighter_left = {
            'gi_color': None,
            'has_competition_belt': False,
            'name': 'Fighter 1',
            'detection_confidence': 0.0,
            'last_seen': None
        }
        
        self.fighter_right = {
            'gi_color': None,
            'has_competition_belt': False,
            'name': 'Fighter 2',
            'detection_confidence': 0.0,
            'last_seen': None
        }
        
        self.referee_bracelet_detected = False
        self.referee_bracelet_confidence = 0.0
        self.setup_complete = False
        
        # Error handling and recovery
        self.initialization_errors = []
        self.frame_processing_errors = 0
        self.max_errors_before_fallback = 5
        
        # Performance tracking
        self.processing_times = []
        self.frame_count = 0
    
    def detect_gi_colors(self, frame) -> Dict[str, str]:
        """
        Detect gi colors of both fighters in the frame
        Returns: {'left': color, 'right': color}
        """
        h, w = frame.shape[:2]
        
        # Define regions for left and right fighters
        left_region = frame[:, :w//2]    # Left half of frame
        right_region = frame[:, w//2:]   # Right half of frame
        
        left_color = self._detect_dominant_gi_color(left_region)
        right_color = self._detect_dominant_gi_color(right_region)
        
        return {
            'left': left_color,
            'right': right_color
        }
    
    def _detect_dominant_gi_color(self, region) -> str:
        """Detect the dominant gi color in a region"""
        # Convert to HSV
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        color_scores = {}
        
        for color_name, color_range in self.color_ranges.items():
            mask = cv2.inRange(hsv, color_range['lower'], color_range['upper'])
            score = cv2.countNonZero(mask)
            color_scores[color_name] = score
        
        # Return color with highest score, or None if all scores are too low
        max_color = max(color_scores.items(), key=lambda x: x[1])
        # Improved threshold with confidence tracking
        min_threshold = 1000 if not self.color_calibration['enabled'] else 500
        return max_color[0] if max_color[1] > min_threshold else None
    
    def detect_competition_belt(self, frame) -> Dict[str, any]:
        """
        Detect green/yellow competition belt with temporal consistency
        Returns: {'left': bool, 'right': bool, 'confidence': dict}
        """
        try:
            h, w = frame.shape[:2]
            
            # Focus on waist area (middle third vertically)
            waist_region = frame[h//3:2*h//3, :]
            
            # Split into left and right sides
            left_waist = waist_region[:, :w//2]
            right_waist = waist_region[:, w//2:]
            
            left_has_belt, left_confidence = self._detect_green_yellow_belt(left_waist)
            right_has_belt, right_confidence = self._detect_green_yellow_belt(right_waist)
            
            # Add to history for temporal consistency
            self.belt_history['left'].append(left_has_belt)
            self.belt_history['right'].append(right_has_belt)
            
            # Keep history size manageable
            if len(self.belt_history['left']) > self.history_size:
                self.belt_history['left'].pop(0)
                self.belt_history['right'].pop(0)
            
            # Apply temporal filtering
            left_consistent = self._get_consistent_detection(self.belt_history['left'])
            right_consistent = self._get_consistent_detection(self.belt_history['right'])
            
            return {
                'left': left_consistent,
                'right': right_consistent,
                'confidence': {
                    'left': left_confidence,
                    'right': right_confidence
                },
                'raw_detection': {
                    'left': left_has_belt,
                    'right': right_has_belt
                }
            }
            
        except Exception as e:
            self.frame_processing_errors += 1
            self.initialization_errors.append(f"Competition belt detection error: {e}")
            return {
                'left': False,
                'right': False,
                'confidence': {'left': 0.0, 'right': 0.0},
                'raw_detection': {'left': False, 'right': False}
            }
    
    def _detect_green_yellow_belt(self, region) -> Tuple[bool, float]:
        """Detect green/yellow striped belt in region with confidence"""
        try:
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            
            # Apply ambient light compensation if enabled
            if self.color_calibration['ambient_light_compensation']:
                hsv = self._apply_light_compensation(hsv)
            
            # Check for both yellow and green separately
            yellow_mask = cv2.inRange(hsv, 
                                    self.yellow_range['lower'], 
                                    self.yellow_range['upper'])
            green_mask = cv2.inRange(hsv, 
                                   self.green_range['lower'], 
                                   self.green_range['upper'])
            
            # Combine masks
            combined_mask = cv2.bitwise_or(yellow_mask, green_mask)
            
            belt_pixels = cv2.countNonZero(combined_mask)
            total_pixels = region.shape[0] * region.shape[1]
            
            # Calculate confidence based on pixel ratio and color distribution
            pixel_ratio = belt_pixels / total_pixels
            confidence = min(pixel_ratio * 200, 1.0)  # Scale to 0-1
            
            # Look for striped pattern (alternating yellow/green)
            stripe_confidence = self._detect_stripe_pattern(yellow_mask, green_mask)
            
            # Combined confidence
            final_confidence = (confidence * 0.7) + (stripe_confidence * 0.3)
            
            # Belt should cover at least 0.5% of the waist region
            belt_detected = pixel_ratio > 0.005 and final_confidence > 0.3
            
            return belt_detected, final_confidence
            
        except Exception as e:
            self.initialization_errors.append(f"Belt detection error: {e}")
            return False, 0.0
    
    def detect_referee_bracelet(self, frame) -> Dict[str, any]:
        """
        Detect green/yellow referee bracelet on right wrist with temporal consistency
        """
        if not self.pose_available:
            return {
                'detected': False,
                'confidence': 0.0,
                'error': 'MediaPipe pose detection not available'
            }
        
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return {
                    'detected': False,
                    'confidence': 0.0,
                    'error': 'No pose landmarks detected'
                }
            
            # Get right wrist landmark with confidence check
            landmarks = results.pose_landmarks.landmark
            h, w = frame.shape[:2]
            
            right_wrist_landmark = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_WRIST]
            
            # Check landmark visibility/confidence
            if right_wrist_landmark.visibility < 0.5:
                return {
                    'detected': False,
                    'confidence': 0.0,
                    'error': 'Right wrist not clearly visible'
                }
            
            right_wrist = (
                int(right_wrist_landmark.x * w),
                int(right_wrist_landmark.y * h)
            )
            
            # Check for green/yellow bracelet around right wrist
            bracelet_detected, detection_confidence = self._detect_bracelet_at_position(frame, right_wrist)
            
            # Add to history for temporal consistency
            self.bracelet_history.append(bracelet_detected)
            if len(self.bracelet_history) > self.history_size:
                self.bracelet_history.pop(0)
            
            # Apply temporal filtering
            consistent_detection = self._get_consistent_detection(self.bracelet_history)
            
            # Update confidence tracking
            self.referee_bracelet_confidence = detection_confidence
            
            return {
                'detected': consistent_detection,
                'confidence': detection_confidence,
                'raw_detection': bracelet_detected,
                'wrist_position': right_wrist,
                'visibility': right_wrist_landmark.visibility
            }
            
        except Exception as e:
            self.frame_processing_errors += 1
            error_msg = f"Error detecting referee bracelet: {e}"
            self.initialization_errors.append(error_msg)
            return {
                'detected': False,
                'confidence': 0.0,
                'error': error_msg
            }
    
    def _detect_bracelet_at_position(self, frame, wrist_pos) -> Tuple[bool, float]:
        """Detect green/yellow bracelet at wrist position with confidence"""
        try:
            x, y = wrist_pos
            h, w = frame.shape[:2]
            
            # Use larger ROI around wrist for better detection
            roi_size = 60  # Increased from 40
            x1, y1 = max(0, x - roi_size), max(0, y - roi_size)
            x2, y2 = min(w, x + roi_size), min(h, y + roi_size)
            
            if x2 <= x1 or y2 <= y1:
                return False, 0.0
            
            roi = frame[y1:y2, x1:x2]
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # Apply light compensation
            if self.color_calibration['ambient_light_compensation']:
                hsv_roi = self._apply_light_compensation(hsv_roi)
            
            # Check for both yellow and green
            yellow_mask = cv2.inRange(hsv_roi,
                                    self.yellow_range['lower'],
                                    self.yellow_range['upper'])
            green_mask = cv2.inRange(hsv_roi,
                                   self.green_range['lower'],
                                   self.green_range['upper'])
            
            combined_mask = cv2.bitwise_or(yellow_mask, green_mask)
            
            bracelet_pixels = cv2.countNonZero(combined_mask)
            total_pixels = roi.shape[0] * roi.shape[1]
            
            pixel_ratio = bracelet_pixels / total_pixels
            
            # Check for circular/band pattern
            contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            band_pattern_confidence = 0.0
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest_contour) > 50:  # Minimum size
                    # Check if contour is roughly circular (bracelet-like)
                    perimeter = cv2.arcLength(largest_contour, True)
                    area = cv2.contourArea(largest_contour)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        band_pattern_confidence = min(circularity * 2, 1.0)
            
            # Combined confidence
            confidence = (pixel_ratio * 10) * 0.6 + band_pattern_confidence * 0.4
            confidence = min(confidence, 1.0)
            
            # Bracelet should cover at least 3% of wrist region (lowered threshold)
            bracelet_detected = pixel_ratio > 0.03 and confidence > 0.3
            
            return bracelet_detected, confidence
            
        except Exception as e:
            self.initialization_errors.append(f"Bracelet detection error: {e}")
            return False, 0.0
    
    def determine_fighter_assignments(self, frame) -> Dict:
        """
        Main function to determine fighter assignments based on IBJJF rules
        """
        import time
        start_time = time.time()
        
        try:
            self.frame_count += 1
            
            # Check for too many processing errors
            if self.frame_processing_errors > self.max_errors_before_fallback:
                return self._get_fallback_assignments()
            
            # Detect gi colors
            gi_colors = self.detect_gi_colors(frame)
            
            # Detect competition belt (now returns more info)
            belt_detection = self.detect_competition_belt(frame)
            
            # Detect referee bracelet (now returns dict)
            referee_bracelet_result = self.detect_referee_bracelet(frame)
            
            # Apply IBJJF rules
            assignments = self._apply_ibjjf_rules(
                gi_colors, 
                belt_detection, 
                referee_bracelet_result['detected']
            )
            
            # Update internal state
            self.fighter_left.update(assignments['left'])
            self.fighter_right.update(assignments['right'])
            self.referee_bracelet_detected = referee_bracelet_result['detected']
            self.referee_bracelet_confidence = referee_bracelet_result['confidence']
            self.setup_complete = True
            
            # Track performance
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            if len(self.processing_times) > 100:  # Keep last 100 measurements
                self.processing_times.pop(0)
            
            return {
                'left': assignments['left'],
                'right': assignments['right'],
                'referee_bracelet': referee_bracelet_result,
                'belt_detection': belt_detection,
                'scoring_assignments': {
                    'referee_left_hand': assignments['left']['name'],
                    'referee_right_hand': assignments['right']['name']
                },
                'performance': {
                    'processing_time': processing_time,
                    'frame_count': self.frame_count,
                    'error_count': self.frame_processing_errors
                },
                'setup_complete': True
            }
            
        except Exception as e:
            self.frame_processing_errors += 1
            self.initialization_errors.append(f"Fighter assignment error: {e}")
            return self._get_fallback_assignments(error=str(e))
    
    def _apply_ibjjf_rules(self, gi_colors, belt_detection, referee_bracelet) -> Dict:
        """
        Apply IBJJF rules to determine final assignments
        """
        left_gi = gi_colors['left']
        right_gi = gi_colors['right']
        left_belt = belt_detection['left']
        right_belt = belt_detection['right']
        
        # Scenario 1: Same gi colors (or both None)
        if left_gi == right_gi or (left_gi is None and right_gi is None):
            return self._handle_same_gi_colors(left_gi, left_belt, right_belt)
        
        # Scenario 2: Different gi colors
        return self._handle_different_gi_colors(left_gi, right_gi, left_belt, right_belt)
    
    def _handle_same_gi_colors(self, gi_color, left_belt, right_belt) -> Dict:
        """Handle scenario where both fighters have same gi color"""
        
        if left_belt and not right_belt:
            # Left fighter has competition belt = goes to referee's RIGHT
            return {
                'left': {
                    'name': 'Fighter 2',
                    'gi_color': gi_color,
                    'has_competition_belt': False,
                    'referee_side': 'left',
                    'scoring_rule': 'Second fighter (no belt)'
                },
                'right': {
                    'name': 'Fighter 1',  
                    'gi_color': gi_color,
                    'has_competition_belt': True,
                    'referee_side': 'right',
                    'scoring_rule': 'First fighter (competition belt)'
                }
            }
        elif right_belt and not left_belt:
            # Right fighter has competition belt = goes to referee's RIGHT  
            return {
                'left': {
                    'name': 'Fighter 1',
                    'gi_color': gi_color,
                    'has_competition_belt': False,
                    'referee_side': 'left',
                    'scoring_rule': 'Second fighter (no belt)'
                },
                'right': {
                    'name': 'Fighter 2',
                    'gi_color': gi_color,
                    'has_competition_belt': True,
                    'referee_side': 'right',
                    'scoring_rule': 'First fighter (competition belt)'
                }
            }
        else:
            # Default assignment when belt detection is unclear
            return {
                'left': {
                    'name': 'Fighter 1',
                    'gi_color': gi_color,
                    'has_competition_belt': False,
                    'referee_side': 'left',
                    'scoring_rule': 'Default left assignment'
                },
                'right': {
                    'name': 'Fighter 2',
                    'gi_color': gi_color,
                    'has_competition_belt': False,
                    'referee_side': 'right',
                    'scoring_rule': 'Default right assignment'
                }
            }
    
    def _handle_different_gi_colors(self, left_gi, right_gi, left_belt, right_belt) -> Dict:
        """Handle scenario with different gi colors"""
        
        # Standard IBJJF color rules
        left_assignment = self._get_color_assignment(left_gi, 'left')
        right_assignment = self._get_color_assignment(right_gi, 'right')
        
        # Handle black gi wildcard scenarios
        if left_gi == 'black' and right_gi in ['white', 'blue']:
            # Black takes opposite position of opponent
            if right_gi == 'white':
                # Black takes blue position (right side)
                left_assignment['referee_side'] = 'right'
                left_assignment['scoring_rule'] = 'Black gi vs white (takes blue position)'
                right_assignment['referee_side'] = 'left' 
                right_assignment['scoring_rule'] = 'White gi vs black'
            elif right_gi == 'blue':
                # Black takes white position (left side)  
                left_assignment['referee_side'] = 'left'
                left_assignment['scoring_rule'] = 'Black gi vs blue (takes white position)'
                right_assignment['referee_side'] = 'right'
                right_assignment['scoring_rule'] = 'Blue gi vs black'
        
        elif right_gi == 'black' and left_gi in ['white', 'blue']:
            # Black takes opposite position of opponent
            if left_gi == 'white':
                # Black takes blue position (right side)
                right_assignment['referee_side'] = 'right'
                right_assignment['scoring_rule'] = 'Black gi vs white (takes blue position)'
                left_assignment['referee_side'] = 'left'
                left_assignment['scoring_rule'] = 'White gi vs black'
            elif left_gi == 'blue':
                # Black takes white position (left side)
                right_assignment['referee_side'] = 'left' 
                right_assignment['scoring_rule'] = 'Black gi vs blue (takes white position)'
                left_assignment['referee_side'] = 'right'
                left_assignment['scoring_rule'] = 'Blue gi vs black'
        
        # Add belt information
        left_assignment['has_competition_belt'] = left_belt
        right_assignment['has_competition_belt'] = right_belt
        
        return {
            'left': left_assignment,
            'right': right_assignment
        }
    
    def _get_color_assignment(self, gi_color, position) -> Dict:
        """Get basic assignment based on gi color"""
        color_rules = {
            'white': 'left',   # White = referee's left hand
            'blue': 'right',   # Blue = referee's right hand  
            'black': position  # Black = wildcard, keep current position initially
        }
        
        return {
            'name': f'Fighter {1 if position == "left" else 2}',
            'gi_color': gi_color,
            'referee_side': color_rules.get(gi_color, position),
            'scoring_rule': f'{gi_color.title()} gi standard rule' if gi_color else 'Unknown gi color'
        }
    
    def _apply_light_compensation(self, hsv_image: np.ndarray) -> np.ndarray:
        """Apply ambient light compensation to HSV image"""
        try:
            # Calculate average brightness
            avg_brightness = np.mean(hsv_image[:, :, 2])
            
            # Adjust V channel based on ambient light
            if avg_brightness < 100:  # Dark environment
                hsv_image[:, :, 2] = np.clip(hsv_image[:, :, 2] * 1.3, 0, 255)
            elif avg_brightness > 180:  # Bright environment
                hsv_image[:, :, 2] = np.clip(hsv_image[:, :, 2] * 0.8, 0, 255)
            
            return hsv_image
            
        except Exception as e:
            self.initialization_errors.append(f"Light compensation error: {e}")
            return hsv_image
    
    def _detect_stripe_pattern(self, yellow_mask: np.ndarray, green_mask: np.ndarray) -> float:
        """Detect alternating stripe pattern in belt"""
        try:
            if yellow_mask.shape != green_mask.shape:
                return 0.0
            
            # Look for horizontal stripes
            h, w = yellow_mask.shape
            stripe_confidence = 0.0
            
            # Sample horizontal lines to detect alternating pattern
            sample_lines = min(h, 10)  # Check up to 10 horizontal lines
            for i in range(0, h, h // sample_lines):
                if i >= h:
                    break
                    
                yellow_line = yellow_mask[i, :]
                green_line = green_mask[i, :]
                
                # Count transitions (yellow to green, green to yellow)
                transitions = 0
                prev_state = 0  # 0=none, 1=yellow, 2=green
                
                for j in range(w):
                    current_state = 0
                    if yellow_line[j] > 0:
                        current_state = 1
                    elif green_line[j] > 0:
                        current_state = 2
                    
                    if prev_state != 0 and current_state != 0 and prev_state != current_state:
                        transitions += 1
                    
                    if current_state != 0:
                        prev_state = current_state
                
                # More transitions indicate striped pattern
                if transitions > 2:  # At least some alternation
                    stripe_confidence += min(transitions / 10.0, 1.0)
            
            return stripe_confidence / sample_lines if sample_lines > 0 else 0.0
            
        except Exception as e:
            self.initialization_errors.append(f"Stripe pattern detection error: {e}")
            return 0.0
    
    def _get_consistent_detection(self, history: List[bool]) -> bool:
        """Apply temporal filtering to detection history"""
        if not history:
            return False
        
        # Require majority consensus from recent history
        recent_count = min(len(history), 5)  # Look at last 5 detections
        recent_history = history[-recent_count:]
        
        positive_count = sum(recent_history)
        return positive_count > (recent_count / 2)  # Majority rule
    
    def _get_fallback_assignments(self, error: str = None) -> Dict:
        """Provide fallback assignments when detection fails"""
        return {
            'left': {
                'name': 'Fighter 1',
                'gi_color': 'unknown',
                'has_competition_belt': False,
                'referee_side': 'left',
                'scoring_rule': 'Fallback assignment',
                'detection_confidence': 0.0
            },
            'right': {
                'name': 'Fighter 2', 
                'gi_color': 'unknown',
                'has_competition_belt': False,
                'referee_side': 'right',
                'scoring_rule': 'Fallback assignment',
                'detection_confidence': 0.0
            },
            'referee_bracelet': {
                'detected': False,
                'confidence': 0.0,
                'error': error or 'Too many processing errors'
            },
            'belt_detection': {
                'left': False,
                'right': False,
                'confidence': {'left': 0.0, 'right': 0.0}
            },
            'scoring_assignments': {
                'referee_left_hand': 'Fighter 1',
                'referee_right_hand': 'Fighter 2'
            },
            'setup_complete': False,
            'error': error or 'System fallback due to processing errors',
            'fallback_mode': True
        }
    
    def calibrate_colors(self, calibration_frames: List[np.ndarray], 
                        known_colors: List[Dict]) -> bool:
        """Calibrate color detection based on known samples"""
        try:
            if len(calibration_frames) != len(known_colors):
                raise ValueError("Calibration frames and known colors must have same length")
            
            calibration_data = {
                'white': {'lower': [], 'upper': []},
                'blue': {'lower': [], 'upper': []},
                'black': {'lower': [], 'upper': []},
                'yellow': {'lower': [], 'upper': []},
                'green': {'lower': [], 'upper': []}
            }
            
            for frame, color_info in zip(calibration_frames, known_colors):
                hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                
                for color_name, region in color_info.items():
                    if color_name in calibration_data:
                        # Extract color region
                        x1, y1, x2, y2 = region['bbox']
                        color_region = hsv_frame[y1:y2, x1:x2]
                        
                        # Calculate color statistics
                        mean_hsv = np.mean(color_region.reshape(-1, 3), axis=0)
                        std_hsv = np.std(color_region.reshape(-1, 3), axis=0)
                        
                        # Create adaptive ranges
                        lower = np.maximum(mean_hsv - 2 * std_hsv, [0, 0, 0])
                        upper = np.minimum(mean_hsv + 2 * std_hsv, [179, 255, 255])
                        
                        calibration_data[color_name]['lower'].append(lower)
                        calibration_data[color_name]['upper'].append(upper)
            
            # Update color ranges with calibrated values
            for color_name, data in calibration_data.items():
                if data['lower'] and data['upper']:
                    avg_lower = np.mean(data['lower'], axis=0).astype(int)
                    avg_upper = np.mean(data['upper'], axis=0).astype(int)
                    
                    if color_name in self.color_ranges:
                        self.color_ranges[color_name] = {
                            'lower': avg_lower,
                            'upper': avg_upper
                        }
                    elif color_name == 'yellow':
                        self.yellow_range = {
                            'lower': avg_lower,
                            'upper': avg_upper
                        }
                    elif color_name == 'green':
                        self.green_range = {
                            'lower': avg_lower,
                            'upper': avg_upper
                        }
            
            self.color_calibration['enabled'] = True
            self.color_calibration['calibration_data'] = calibration_data
            
            return True
            
        except Exception as e:
            self.initialization_errors.append(f"Color calibration error: {e}")
            return False
    
    def get_performance_metrics(self) -> Dict:
        """Get system performance metrics"""
        avg_processing_time = (sum(self.processing_times) / len(self.processing_times) 
                              if self.processing_times else 0.0)
        
        return {
            'frame_count': self.frame_count,
            'error_count': self.frame_processing_errors,
            'error_rate': self.frame_processing_errors / max(self.frame_count, 1),
            'avg_processing_time_ms': avg_processing_time * 1000,
            'fps_estimate': 1.0 / avg_processing_time if avg_processing_time > 0 else 0.0,
            'pose_detection_available': self.pose_available,
            'calibration_enabled': self.color_calibration['enabled'],
            'recent_errors': self.initialization_errors[-5:],  # Last 5 errors
            'system_healthy': self.frame_processing_errors < self.max_errors_before_fallback
        }
    
    def reset_system(self):
        """Reset system state and error counters"""
        self.fighter_left = {
            'gi_color': None,
            'has_competition_belt': False,
            'name': 'Fighter 1',
            'detection_confidence': 0.0,
            'last_seen': None
        }
        
        self.fighter_right = {
            'gi_color': None,
            'has_competition_belt': False,
            'name': 'Fighter 2',
            'detection_confidence': 0.0,
            'last_seen': None
        }
        
        self.referee_bracelet_detected = False
        self.referee_bracelet_confidence = 0.0
        self.setup_complete = False
        
        # Clear histories
        self.bracelet_history = []
        self.belt_history = {'left': [], 'right': []}
        
        # Reset error tracking
        self.initialization_errors = []
        self.frame_processing_errors = 0
        self.processing_times = []
        self.frame_count = 0
    
    def get_current_assignments(self) -> Dict:
        """Get current fighter assignments with comprehensive status"""
        if not self.setup_complete:
            return {
                'setup_complete': False,
                'message': 'Fighter identification not yet complete',
                'errors': self.initialization_errors,
                'frame_processing_errors': self.frame_processing_errors
            }
        
        # Calculate average processing time
        avg_processing_time = (sum(self.processing_times) / len(self.processing_times) 
                              if self.processing_times else 0.0)
        
        return {
            'setup_complete': True,
            'left': self.fighter_left,
            'right': self.fighter_right,
            'referee_bracelet_detected': self.referee_bracelet_detected,
            'referee_bracelet_confidence': self.referee_bracelet_confidence,
            'scoring_map': {
                'referee_left_hand_scores_for': self.fighter_left['name'],
                'referee_right_hand_scores_for': self.fighter_right['name']
            },
            'system_status': {
                'pose_detection_available': self.pose_available,
                'color_calibration_enabled': self.color_calibration['enabled'],
                'frame_count': self.frame_count,
                'error_count': self.frame_processing_errors,
                'avg_processing_time_ms': avg_processing_time * 1000,
                'errors': self.initialization_errors
            }
        }