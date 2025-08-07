import mediapipe as mp
import cv2
import numpy as np

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

class FingerCounter:
    """Count fingers and detect referee arm with bracelet"""
    
    def __init__(self):
        # Initialize MediaPipe Hands for finger counting
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Initialize MediaPipe Pose for arm detection
        try:
            self.pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5
            )
            self.pose_available = True
        except Exception as e:
            print(f"Warning: MediaPipe pose detection not available: {e}")
            self.pose_available = False
        
        # Green/yellow striped bracelet detection parameters (IBJJF referee bracelet)
        self.green_yellow_bracelet_lower = np.array([35, 100, 100])  # Green-yellow range
        self.green_yellow_bracelet_upper = np.array([85, 255, 255])
        
        # Yellow-green stripe belt detection (dual-belt fighter)
        self.yellow_green_lower = np.array([35, 100, 100])  # Yellow-green color range
        self.yellow_green_upper = np.array([85, 255, 255])

    def count_fingers(self, frame):
        """Count fingers on each detected hand"""
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe Hands
            results = self.hands.process(rgb_frame)
            
            finger_counts = []
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Count fingers for this hand
                    finger_count = self._count_fingers_for_hand(hand_landmarks, frame.shape)
                    finger_counts.append(finger_count)
            
            return finger_counts
            
        except Exception as e:
            print(f"Error counting fingers: {e}")
            return []

    def _count_fingers_for_hand(self, landmarks, frame_shape):
        """Count fingers for a single hand"""
        try:
            h, w, _ = frame_shape
            
            # Get fingertip landmarks
            fingertips = [
                mp_hands.HandLandmark.THUMB_TIP,
                mp_hands.HandLandmark.INDEX_FINGER_TIP,
                mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
                mp_hands.HandLandmark.RING_FINGER_TIP,
                mp_hands.HandLandmark.PINKY_TIP
            ]
            
            # Get pip (second joint) landmarks for comparison
            pip_joints = [
                mp_hands.HandLandmark.THUMB_IP,
                mp_hands.HandLandmark.INDEX_FINGER_PIP,
                mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
                mp_hands.HandLandmark.RING_FINGER_PIP,
                mp_hands.HandLandmark.PINKY_PIP
            ]
            
            finger_count = 0
            
            for i, (tip, pip) in enumerate(zip(fingertips, pip_joints)):
                tip_y = landmarks.landmark[tip].y * h
                pip_y = landmarks.landmark[pip].y * h
                
                # For thumb, check x coordinate instead of y
                if i == 0:  # Thumb
                    tip_x = landmarks.landmark[tip].x * w
                    pip_x = landmarks.landmark[pip].x * w
                    if tip_x < pip_x:  # Thumb is extended
                        finger_count += 1
                else:  # Other fingers
                    if tip_y < pip_y:  # Finger is extended
                        finger_count += 1
            
            return finger_count
            
        except Exception as e:
            print(f"Error counting fingers for hand: {e}")
            return 0

    def detect_referee_arm_with_bracelet(self, frame):
        """Detect which arm has the green/yellow striped bracelet (IBJJF referee bracelet)"""
        if not self.pose_available:
            return None, 0.0
            
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe Pose
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return None, 0.0
            
            # Get wrist landmarks
            landmarks = results.pose_landmarks.landmark
            h, w, _ = frame.shape
            
            # Convert landmarks to pixel coordinates
            left_wrist = (int(landmarks[mp_pose.PoseLandmark.LEFT_WRIST].x * w),
                         int(landmarks[mp_pose.PoseLandmark.LEFT_WRIST].y * h))
            right_wrist = (int(landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].x * w),
                          int(landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y * h))
            
            # Check for blue bracelet on each wrist
            left_bracelet = self._detect_blue_bracelet(frame, left_wrist)
            right_bracelet = self._detect_blue_bracelet(frame, right_wrist)
            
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

    def _detect_blue_bracelet(self, image, wrist_pos):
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

    def detect_yellow_green_stripe(self, image):
        """Detect yellow-green stripe belt (dual-belt fighter)"""
        try:
            # Convert BGR to HSV
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # Detect yellow-green color (stripe belt)
            yellow_green_mask = cv2.inRange(hsv, self.yellow_green_lower, self.yellow_green_upper)
            
            # Calculate area
            total_area = image.shape[0] * image.shape[1]
            threshold = 0.001  # 0.1% of image area
            
            yellow_green_ratio = cv2.countNonZero(yellow_green_mask) / total_area
            
            if yellow_green_ratio > threshold:
                return {'yellow_green_stripe': yellow_green_ratio}
            else:
                return {}
            
        except Exception as e:
            print(f"Error detecting yellow-green stripe: {e}")
            return {}

    def detect_fighter_positions(self, image):
        """Detect positions of fighters based on yellow-green stripe belt"""
        try:
            # Split image into left and right halves
            h, w = image.shape[:2]
            left_half = image[:, :w//2]
            right_half = image[:, w//2:]
            
            # Detect yellow-green stripe in each half
            left_stripe = self.detect_yellow_green_stripe(left_half)
            right_stripe = self.detect_yellow_green_stripe(right_half)
            
            fighter_positions = {}
            
            # Map yellow-green stripe to dual-belt fighter
            # The fighter with yellow-green stripe is the dual-belt fighter
            
            if 'yellow_green_stripe' in left_stripe:
                fighter_positions['dual_belt_fighter'] = 'left'
            elif 'yellow_green_stripe' in right_stripe:
                fighter_positions['dual_belt_fighter'] = 'right'
            
            return fighter_positions
            
        except Exception as e:
            print(f"Error detecting fighter positions: {e}")
            return {}

    def analyze_frame(self, frame):
        """Complete frame analysis: fingers, referee arm, and fighter positions"""
        try:
            # Count fingers
            finger_counts = self.count_fingers(frame)
            
            # Detect referee arm with bracelet
            referee_arm, arm_confidence = self.detect_referee_arm_with_bracelet(frame)
            
            # Detect fighter positions
            fighter_positions = self.detect_fighter_positions(frame)
            
            return {
                'finger_counts': finger_counts,
                'referee_arm': referee_arm,
                'arm_confidence': arm_confidence,
                'fighter_positions': fighter_positions
            }
            
        except Exception as e:
            print(f"Error analyzing frame: {e}")
            return {
                'finger_counts': [],
                'referee_arm': None,
                'arm_confidence': 0.0,
                'fighter_positions': {}
            }

# Global instance
try:
    finger_counter = FingerCounter()
except Exception as e:
    print(f"Warning: Could not initialize finger counter: {e}")
    finger_counter = None

def count_fingers(frame):
    """Count fingers in frame"""
    if finger_counter is None:
        return []
    return finger_counter.count_fingers(frame)

def detect_referee_arm_with_bracelet(frame):
    """Detect referee arm with bracelet"""
    if finger_counter is None:
        return None, 0.0
    return finger_counter.detect_referee_arm_with_bracelet(frame)

def detect_yellow_green_stripe(image):
    """Detect yellow-green stripe belt"""
    if finger_counter is None:
        return {}
    return finger_counter.detect_yellow_green_stripe(image)

def detect_fighter_positions(image):
    """Detect fighter positions"""
    if finger_counter is None:
        return {}
    return finger_counter.detect_fighter_positions(image)

def analyze_frame(frame):
    """Complete frame analysis"""
    if finger_counter is None:
        return {
            'finger_counts': [],
            'referee_arm': None,
            'arm_confidence': 0.0,
            'fighter_positions': {}
        }
    return finger_counter.analyze_frame(frame) 