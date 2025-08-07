import cv2
import numpy as np
import mediapipe as mp
from utils import crop_hand_region

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

class WinnerDetector:
    """Detect winner based on referee arm raise and fighter belt colors"""
    
    def __init__(self):
        # Initialize pose detection with error handling
        try:
            self.pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=2,
                enable_segmentation=False,
                min_detection_confidence=0.5
            )
            self.pose_available = True
        except Exception as e:
            print(f"Warning: MediaPipe pose detection not available: {e}")
            self.pose_available = False
        
        # Belt color detection parameters
        self.red_belt_lower = np.array([0, 100, 100])  # HSV for red
        self.red_belt_upper = np.array([10, 255, 255])
        self.red_belt_lower2 = np.array([160, 100, 100])  # Red wraps around HSV
        self.red_belt_upper2 = np.array([180, 255, 255])
        
        self.blue_belt_lower = np.array([100, 100, 100])  # HSV for blue
        self.blue_belt_upper = np.array([130, 255, 255])
        
        # Green belt detection (for dual-belt system)
        self.green_belt_lower = np.array([40, 100, 100])  # HSV for green
        self.green_belt_upper = np.array([80, 255, 255])
        
        # Yellow stripe detection (for dual-belt system)
        self.yellow_stripe_lower = np.array([20, 100, 100])  # HSV for yellow
        self.yellow_stripe_upper = np.array([30, 255, 255])
        
        # Referee bracelet detection (blue bracelet)
        self.blue_bracelet_lower = np.array([100, 150, 150])  # HSV for blue bracelet
        self.blue_bracelet_upper = np.array([130, 255, 255])

    def detect_referee_arm_with_bracelet(self, frame):
        """Detect which arm the referee uses based on blue bracelet"""
        if not self.pose_available:
            return None, 0.0
            
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process image with MediaPipe Pose
            results = self.pose.process(rgb_image)
            
            if not results.pose_landmarks:
                return None, 0.0
            
            # Get wrist landmarks
            landmarks = results.pose_landmarks.landmark
            
            # Get image dimensions
            h, w, _ = frame.shape
            
            # Convert landmarks to pixel coordinates
            left_wrist = (int(landmarks[mp_pose.PoseLandmark.LEFT_WRIST].x * w),
                         int(landmarks[mp_pose.PoseLandmark.LEFT_WRIST].y * h))
            right_wrist = (int(landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].x * w),
                          int(landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y * h))
            
            # Check for blue bracelet on each wrist
            left_bracelet = self.detect_blue_bracelet(frame, left_wrist)
            right_bracelet = self.detect_blue_bracelet(frame, right_wrist)
            
            # Determine which arm has the bracelet
            if left_bracelet > right_bracelet and left_bracelet > 0.1:
                return 'left', left_bracelet
            elif right_bracelet > left_bracelet and right_bracelet > 0.1:
                return 'right', right_bracelet
            else:
                return None, 0.0
                
        except Exception as e:
            print(f"Error detecting referee arm with bracelet: {e}")
            return None, 0.0

    def detect_blue_bracelet(self, image, wrist_pos):
        """Detect blue bracelet around wrist position"""
        try:
            # Define region around wrist
            x, y = wrist_pos
            h, w = image.shape[:2]
            
            # Create region of interest around wrist
            roi_size = 50
            x1 = max(0, x - roi_size)
            y1 = max(0, y - roi_size)
            x2 = min(w, x + roi_size)
            y2 = min(h, y + roi_size)
            
            if x2 <= x1 or y2 <= y1:
                return 0.0
            
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return 0.0
            
            # Convert to HSV
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # Detect blue color (bracelet)
            blue_mask = cv2.inRange(hsv_roi, self.blue_bracelet_lower, self.blue_bracelet_upper)
            
            # Calculate ratio of blue pixels
            total_pixels = roi.shape[0] * roi.shape[1]
            blue_pixels = cv2.countNonZero(blue_mask)
            blue_ratio = blue_pixels / total_pixels if total_pixels > 0 else 0.0
            
            return blue_ratio
            
        except Exception as e:
            print(f"Error detecting blue bracelet: {e}")
            return 0.0

    def detect_dual_belts(self, image):
        """Detect dual-belt combinations (e.g., blue + yellow/green stripe)"""
        try:
            # Convert BGR to HSV
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # Detect different belt colors
            red_mask1 = cv2.inRange(hsv, self.red_belt_lower, self.red_belt_upper)
            red_mask2 = cv2.inRange(hsv, self.red_belt_lower2, self.red_belt_upper2)
            red_mask = red_mask1 + red_mask2
            
            blue_mask = cv2.inRange(hsv, self.blue_belt_lower, self.blue_belt_upper)
            green_mask = cv2.inRange(hsv, self.green_belt_lower, self.green_belt_upper)
            yellow_mask = cv2.inRange(hsv, self.yellow_stripe_lower, self.yellow_stripe_upper)
            
            # Calculate areas
            total_area = image.shape[0] * image.shape[1]
            threshold = 0.001  # 0.1% of image area
            
            belts_detected = {}
            
            if cv2.countNonZero(red_mask) / total_area > threshold:
                belts_detected['red'] = cv2.countNonZero(red_mask) / total_area
            if cv2.countNonZero(blue_mask) / total_area > threshold:
                belts_detected['blue'] = cv2.countNonZero(blue_mask) / total_area
            if cv2.countNonZero(green_mask) / total_area > threshold:
                belts_detected['green'] = cv2.countNonZero(green_mask) / total_area
            if cv2.countNonZero(yellow_mask) / total_area > threshold:
                belts_detected['yellow'] = cv2.countNonZero(yellow_mask) / total_area
            
            return belts_detected
            
        except Exception as e:
            print(f"Error detecting dual belts: {e}")
            return {}

    def detect_fighter_positions(self, image):
        """Detect positions of fighters based on dual-belt combinations"""
        try:
            # Split image into left and right halves
            h, w = image.shape[:2]
            left_half = image[:, :w//2]
            right_half = image[:, w//2:]
            
            # Detect belts in each half
            left_belts = self.detect_dual_belts(left_half)
            right_belts = self.detect_dual_belts(right_half)
            
            fighter_positions = {}
            
            # Map belt combinations to fighters
            # Blue + Yellow stripe = Green belt fighter
            # Blue belt only = Blue belt fighter
            # Red belt = Red belt fighter
            
            # Check left side
            if 'blue' in left_belts and 'yellow' in left_belts:
                fighter_positions['green'] = 'left'
            elif 'blue' in left_belts:
                fighter_positions['blue'] = 'left'
            elif 'red' in left_belts:
                fighter_positions['red'] = 'left'
            
            # Check right side
            if 'blue' in right_belts and 'yellow' in right_belts:
                fighter_positions['green'] = 'right'
            elif 'blue' in right_belts:
                fighter_positions['blue'] = 'right'
            elif 'red' in right_belts:
                fighter_positions['red'] = 'right'
            
            return fighter_positions
            
        except Exception as e:
            print(f"Error detecting fighter positions: {e}")
            return {}

    def detect_arm_raise(self, image):
        """Detect if referee is raising an arm and which one"""
        if not self.pose_available:
            return None, 0.0
            
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process image with MediaPipe Pose
            results = self.pose.process(rgb_image)
            
            if not results.pose_landmarks:
                return None, 0.0
            
            # Get shoulder and wrist landmarks
            landmarks = results.pose_landmarks.landmark
            
            # Get image dimensions
            h, w, _ = image.shape
            
            # Convert landmarks to pixel coordinates
            left_shoulder = (int(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].x * w),
                           int(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y * h))
            right_shoulder = (int(landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].x * w),
                            int(landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y * h))
            left_wrist = (int(landmarks[mp_pose.PoseLandmark.LEFT_WRIST].x * w),
                         int(landmarks[mp_pose.PoseLandmark.LEFT_WRIST].y * h))
            right_wrist = (int(landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].x * w),
                          int(landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y * h))
            
            # Calculate arm raise heights
            left_arm_raise = left_shoulder[1] - left_wrist[1]  # Higher wrist = lower value
            right_arm_raise = right_shoulder[1] - right_wrist[1]
            
            # Threshold for arm raise detection
            raise_threshold = 50  # pixels
            
            # Determine which arm is raised
            if left_arm_raise > raise_threshold and left_arm_raise > right_arm_raise:
                return 'left', left_arm_raise / 100.0  # Normalize confidence
            elif right_arm_raise > raise_threshold and right_arm_raise > left_arm_raise:
                return 'right', right_arm_raise / 100.0
            else:
                return None, 0.0
                
        except Exception as e:
            print(f"Error detecting arm raise: {e}")
            return None, 0.0

    def determine_winner(self, image, arm_raise_side=None, arm_raise_confidence=0.0):
        """Determine winner based on arm raise and fighter positions"""
        try:
            # If no arm raise detected, return None
            if arm_raise_side is None or arm_raise_confidence < 0.3:
                return None, 0.0
            
            # Detect fighter positions
            fighter_positions = self.detect_fighter_positions(image)
            
            if not fighter_positions:
                # If we can't detect fighters, use default mapping
                # Left arm raise = green fighter wins, right arm raise = blue fighter wins
                if arm_raise_side == 'left':
                    return 'green', arm_raise_confidence
                elif arm_raise_side == 'right':
                    return 'blue', arm_raise_confidence
                else:
                    return None, 0.0
            
            # Determine winner based on arm raise and fighter positions
            if arm_raise_side == 'left':
                # Left arm raised - winner is on the left side
                if 'green' in fighter_positions and fighter_positions['green'] == 'left':
                    return 'green', arm_raise_confidence
                elif 'blue' in fighter_positions and fighter_positions['blue'] == 'left':
                    return 'blue', arm_raise_confidence
                elif 'red' in fighter_positions and fighter_positions['red'] == 'left':
                    return 'red', arm_raise_confidence
                else:
                    # Fallback: assume green is on left
                    return 'green', arm_raise_confidence * 0.8
            
            elif arm_raise_side == 'right':
                # Right arm raised - winner is on the right side
                if 'green' in fighter_positions and fighter_positions['green'] == 'right':
                    return 'green', arm_raise_confidence
                elif 'blue' in fighter_positions and fighter_positions['blue'] == 'right':
                    return 'blue', arm_raise_confidence
                elif 'red' in fighter_positions and fighter_positions['red'] == 'right':
                    return 'red', arm_raise_confidence
                else:
                    # Fallback: assume blue is on right
                    return 'blue', arm_raise_confidence * 0.8
            
            return None, 0.0
            
        except Exception as e:
            print(f"Error determining winner: {e}")
            return None, 0.0

    def analyze_match_end(self, image):
        """Complete analysis for match end detection"""
        try:
            # Detect arm raise
            arm_side, arm_confidence = self.detect_arm_raise(image)
            
            # Determine winner
            winner, winner_confidence = self.determine_winner(image, arm_side, arm_confidence)
            
            return {
                'arm_raised': arm_side is not None,
                'arm_side': arm_side,
                'arm_confidence': arm_confidence,
                'winner': winner,
                'winner_confidence': winner_confidence,
                'fighters_detected': self.detect_fighter_positions(image)
            }
            
        except Exception as e:
            print(f"Error analyzing match end: {e}")
            return {
                'arm_raised': False,
                'arm_side': None,
                'arm_confidence': 0.0,
                'winner': None,
                'winner_confidence': 0.0,
                'fighters_detected': {}
            }

# Global instance - initialize with error handling
try:
    winner_detector = WinnerDetector()
except Exception as e:
    print(f"Warning: Could not initialize winner detector: {e}")
    winner_detector = None

def detect_winner(image):
    """Main function to detect winner from image"""
    if winner_detector is None:
        return {
            'arm_raised': False,
            'arm_side': None,
            'arm_confidence': 0.0,
            'winner': None,
            'winner_confidence': 0.0,
            'fighters_detected': {}
        }
    return winner_detector.analyze_match_end(image)

def detect_referee_arm_with_bracelet(frame):
    """Detect which arm the referee uses based on blue bracelet"""
    if winner_detector is None:
        return None, 0.0
    return winner_detector.detect_referee_arm_with_bracelet(frame)

def detect_dual_belts(image):
    """Detect dual-belt combinations"""
    if winner_detector is None:
        return {}
    return winner_detector.detect_dual_belts(image)

def detect_arm_raise(image):
    """Detect arm raise from image"""
    if winner_detector is None:
        return None, 0.0
    return winner_detector.detect_arm_raise(image)

def detect_belt_colors(image):
    """Detect belt colors in image"""
    if winner_detector is None:
        return {}
    return winner_detector.detect_dual_belts(image)

def determine_winner_from_arm_raise(image, arm_side, confidence):
    """Determine winner from arm raise information"""
    if winner_detector is None:
        return None, 0.0
    return winner_detector.determine_winner(image, arm_side, confidence) 