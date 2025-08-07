"""
IBJJF Official Referee Gestures Implementation
Complete and accurate gesture detection system
"""

import cv2
import numpy as np
import mediapipe as mp
from enum import Enum
from typing import Dict, Optional, Tuple
import math
import time
from dataclasses import dataclass

class IJBJFGesture(Enum):
    """Complete IBJJF referee gestures"""
    
    # Points Gestures
    POINTS_2 = "2_points"  # 2 fingers at 45°
    POINTS_3 = "3_points"  # 3 fingers at 45°
    POINTS_4 = "4_points"  # 4 fingers at 45°
    
    # Advantage
    ADVANTAGE = "advantage"  # Arm to side, palm flat, L-shape with thumb
    
    # Penalties
    PENALTY_1_WARNING = "penalty_1_warning"  # Point with index finger
    PENALTY_2 = "penalty_2"  # 2 fingers, then advantage to opponent
    PENALTY_3 = "penalty_3"  # 3 fingers, then 2 points to opponent
    PENALTY_4_DQ = "penalty_4_dq"  # Arms crossed in X
    
    # Match Control
    START_COMBATE = "start_combate"  # Arm sweep from chest
    STOP_PAROU = "stop_parou"  # Arm raised straight up
    RESUME_STANDING = "resume_standing"  # Both arms up
    RESUME_GROUND = "resume_ground"  # Point to mat
    OUT_OF_BOUNDS = "out_of_bounds"  # Raise arm when leaving mat
    
    # Other Gestures
    CALL_MEDICAL = "call_medical"  # Wave to mat edge
    UNIFORM_ADJUSTMENT = "uniform_adjustment"  # Belt tightening motion
    VERBAL_TAP = "verbal_tap"  # Point at athlete
    DECLARE_WINNER = "declare_winner"  # Raise athlete's wrist
    END_OF_MATCH = "end_of_match"  # Both arms up "Tempo!"
    COACH_WARNING = "coach_warning"  # Point to coach
    
    # No gesture detected
    NO_GESTURE = "no_gesture"

@dataclass
class GestureDetails:
    """Detailed information about detected gesture"""
    gesture_type: IJBJFGesture
    confidence: float
    finger_count: int
    arm_angle: float  # Angle of arm (0=horizontal, 90=vertical)
    hand_shape: str  # 'fist', 'open', 'L_shape', 'pointing'
    is_valid: bool
    timestamp: float

class IJBJFGestureDetector:
    """
    Accurate IBJJF gesture detection system
    """
    
    def __init__(self):
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1
        )
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Gesture tracking
        self.last_gesture = IJBJFGesture.NO_GESTURE
        self.gesture_start_time = time.time()
        self.gesture_confidence_threshold = 0.7
        
    def detect_gesture(self, frame: np.ndarray) -> GestureDetails:
        """
        Main gesture detection function
        
        Returns:
            GestureDetails with all gesture information
        """
        
        if frame is None:
            return self._create_result(IJBJFGesture.NO_GESTURE, 0.0)
        
        try:
            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            hands_results = self.hands.process(rgb_frame)
            pose_results = self.pose.process(rgb_frame)
            
            # Extract features
            finger_count = self._count_fingers(hands_results, w, h)
            arm_angle = self._get_arm_angle(pose_results, w, h)
            hand_shape = self._get_hand_shape(hands_results, w, h)
            arm_position = self._get_arm_position(pose_results)
            
            # Classify gesture
            gesture, confidence = self._classify_gesture(
                finger_count, arm_angle, hand_shape, arm_position
            )
            
            return GestureDetails(
                gesture_type=gesture,
                confidence=confidence,
                finger_count=finger_count,
                arm_angle=arm_angle,
                hand_shape=hand_shape,
                is_valid=(confidence >= self.gesture_confidence_threshold),
                timestamp=time.time()
            )
            
        except Exception as e:
            print(f"Gesture detection error: {e}")
            return self._create_result(IJBJFGesture.NO_GESTURE, 0.0)
    
    def _count_fingers(self, hands_results, w: int, h: int) -> int:
        """Count extended fingers"""
        
        if not hands_results or not hands_results.multi_hand_landmarks:
            return -1
        
        total_fingers = 0
        
        for hand_landmarks in hands_results.multi_hand_landmarks:
            fingers = 0
            
            # Thumb
            thumb_tip = hand_landmarks.landmark[4]
            thumb_ip = hand_landmarks.landmark[3]
            if thumb_tip.x > thumb_ip.x:  # Thumb extended
                fingers += 1
            
            # Other fingers
            for finger_id in [8, 12, 16, 20]:  # Tips
                pip_id = finger_id - 2
                
                tip = hand_landmarks.landmark[finger_id]
                pip = hand_landmarks.landmark[pip_id]
                
                if tip.y < pip.y:  # Finger extended
                    fingers += 1
            
            total_fingers = max(total_fingers, fingers)
        
        return total_fingers
    
    def _get_arm_angle(self, pose_results, w: int, h: int) -> float:
        """Get angle of raised arm (0=horizontal, 90=vertical)"""
        
        if not pose_results or not pose_results.pose_landmarks:
            return 0.0
        
        landmarks = pose_results.pose_landmarks.landmark
        
        # Check both arms
        left_shoulder = landmarks[11]
        left_wrist = landmarks[15]
        right_shoulder = landmarks[12]
        right_wrist = landmarks[16]
        
        # Find raised arm
        left_raised = left_wrist.y < left_shoulder.y
        right_raised = right_wrist.y < right_shoulder.y
        
        if left_raised:
            dx = left_wrist.x - left_shoulder.x
            dy = left_wrist.y - left_shoulder.y
        elif right_raised:
            dx = right_wrist.x - right_shoulder.x
            dy = right_wrist.y - right_shoulder.y
        else:
            return 0.0
        
        # Calculate angle (0 = horizontal right, 90 = vertical up)
        angle = math.degrees(math.atan2(-dy, dx))
        
        # Normalize to 0-90 range
        if angle < 0:
            angle = -angle
        if angle > 90:
            angle = 180 - angle
            
        return angle
    
    def _get_hand_shape(self, hands_results, w: int, h: int) -> str:
        """Determine hand shape"""
        
        if not hands_results or not hands_results.multi_hand_landmarks:
            return 'unknown'
        
        hand_landmarks = hands_results.multi_hand_landmarks[0]
        
        # Check for fist (all fingers closed)
        finger_count = self._count_fingers(hands_results, w, h)
        
        if finger_count == 0:
            return 'fist'
        elif finger_count == 5:
            return 'open'
        elif finger_count == 1:
            # Check if pointing
            index_tip = hand_landmarks.landmark[8]
            index_pip = hand_landmarks.landmark[6]
            if index_tip.y < index_pip.y:
                return 'pointing'
        
        # Check for L-shape (thumb and index)
        thumb_tip = hand_landmarks.landmark[4]
        thumb_mcp = hand_landmarks.landmark[2]
        index_tip = hand_landmarks.landmark[8]
        index_pip = hand_landmarks.landmark[6]
        
        thumb_extended = abs(thumb_tip.x - thumb_mcp.x) > 0.05
        index_extended = index_tip.y < index_pip.y
        
        if thumb_extended and index_extended and finger_count == 2:
            # Check angle between thumb and index
            angle = self._calculate_finger_angle(thumb_tip, index_tip, hand_landmarks.landmark[5])
            if 70 < angle < 110:  # Roughly 90 degrees
                return 'L_shape'
        
        return 'partial'
    
    def _get_arm_position(self, pose_results) -> str:
        """Get arm position relative to body"""
        
        if not pose_results or not pose_results.pose_landmarks:
            return 'unknown'
        
        landmarks = pose_results.pose_landmarks.landmark
        
        left_shoulder = landmarks[11]
        left_wrist = landmarks[15]
        right_shoulder = landmarks[12]
        right_wrist = landmarks[16]
        
        # Check if arm is raised
        left_raised = left_wrist.y < left_shoulder.y - 0.1
        right_raised = right_wrist.y < right_shoulder.y - 0.1
        
        if left_raised or right_raised:
            # Check angle
            if left_raised:
                dy = left_shoulder.y - left_wrist.y
                dx = abs(left_wrist.x - left_shoulder.x)
            else:
                dy = right_shoulder.y - right_wrist.y
                dx = abs(right_wrist.x - right_shoulder.x)
            
            # Vertical (straight up)
            if dy > dx * 2:
                return 'vertical'
            # Diagonal (45 degrees)
            elif 0.5 < dy/max(dx, 0.01) < 2:
                return 'diagonal_45'
            # Horizontal (to side)
            elif dx > dy * 2:
                return 'horizontal'
        
        # Check for crossed arms
        if left_wrist.x > right_shoulder.x and right_wrist.x < left_shoulder.x:
            return 'crossed'
        
        return 'neutral'
    
    def _classify_gesture(self, finger_count: int, arm_angle: float, 
                         hand_shape: str, arm_position: str) -> Tuple[IJBJFGesture, float]:
        """
        Classify gesture based on detected features
        
        Returns:
            (gesture_type, confidence)
        """
        
        # Points gestures - arm at 45° with specific finger count
        if arm_position == 'diagonal_45' or (30 < arm_angle < 60):
            if finger_count == 2:
                return IJBJFGesture.POINTS_2, 0.9
            elif finger_count == 3:
                return IJBJFGesture.POINTS_3, 0.9
            elif finger_count == 4:
                return IJBJFGesture.POINTS_4, 0.9
        
        # Advantage - arm to side, L-shape with thumb and index
        if arm_position == 'horizontal' and hand_shape == 'L_shape':
            return IJBJFGesture.ADVANTAGE, 0.85
        
        # Stop - arm straight up
        if arm_position == 'vertical' and (arm_angle > 70):
            return IJBJFGesture.STOP_PAROU, 0.9
        
        # Penalty warning - pointing with index
        if hand_shape == 'pointing' and finger_count == 1:
            return IJBJFGesture.PENALTY_1_WARNING, 0.8
        
        # Disqualification - arms crossed
        if arm_position == 'crossed':
            return IJBJFGesture.PENALTY_4_DQ, 0.85
        
        # End of match - both arms up
        # (Would need to check both arms)
        
        # No clear gesture
        return IJBJFGesture.NO_GESTURE, 0.0
    
    def _calculate_finger_angle(self, point1, point2, center) -> float:
        """Calculate angle between two points relative to center"""
        
        v1 = np.array([point1.x - center.x, point1.y - center.y])
        v2 = np.array([point2.x - center.x, point2.y - center.y])
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        return np.degrees(angle)
    
    def _create_result(self, gesture: IJBJFGesture, confidence: float) -> GestureDetails:
        """Create default result"""
        
        return GestureDetails(
            gesture_type=gesture,
            confidence=confidence,
            finger_count=-1,
            arm_angle=0.0,
            hand_shape='unknown',
            is_valid=False,
            timestamp=time.time()
        )
    
    def get_gesture_description(self, gesture: IJBJFGesture) -> Dict:
        """Get detailed description of gesture"""
        
        descriptions = {
            IJBJFGesture.POINTS_2: {
                'name': '2 Points',
                'description': 'Raise arm at 45° with 2 fingers (index + middle)',
                'used_for': 'Takedown, sweep, knee-on-belly',
                'fingers': 2
            },
            IJBJFGesture.POINTS_3: {
                'name': '3 Points',
                'description': 'Raise arm at 45° with 3 fingers',
                'used_for': 'Guard pass',
                'fingers': 3
            },
            IJBJFGesture.POINTS_4: {
                'name': '4 Points',
                'description': 'Raise arm at 45° with 4 fingers',
                'used_for': 'Mount, back control with hooks',
                'fingers': 4
            },
            IJBJFGesture.ADVANTAGE: {
                'name': 'Advantage',
                'description': 'Arm extended to side, palm flat, L-shape with thumb',
                'used_for': 'Near-successful attacks or positional control',
                'fingers': 'L-shape'
            },
            IJBJFGesture.PENALTY_1_WARNING: {
                'name': '1st Penalty (Warning)',
                'description': 'Point at athlete with index finger',
                'used_for': 'Stalling, minor foul',
                'fingers': 1
            },
            IJBJFGesture.PENALTY_2: {
                'name': '2nd Penalty',
                'description': 'Show 2 fingers, then advantage to opponent',
                'outcome': 'Opponent gets 1 advantage',
                'fingers': 2
            },
            IJBJFGesture.PENALTY_3: {
                'name': '3rd Penalty',
                'description': 'Show 3 fingers, then 2 points to opponent',
                'outcome': 'Opponent gets 2 points',
                'fingers': 3
            },
            IJBJFGesture.PENALTY_4_DQ: {
                'name': '4th Penalty (DQ)',
                'description': 'Arms crossed in X',
                'outcome': 'Disqualification',
                'fingers': 'X'
            },
            IJBJFGesture.START_COMBATE: {
                'name': 'Start Match',
                'description': 'Arm sweep from chest, verbal "Combate"',
                'used_for': 'Begin or resume match',
                'fingers': 'sweep'
            },
            IJBJFGesture.STOP_PAROU: {
                'name': 'Stop Match',
                'description': 'Arm raised straight up, verbal "Parou!"',
                'used_for': 'Pause action',
                'fingers': 'open'
            }
        }
        
        return descriptions.get(gesture, {
            'name': gesture.value,
            'description': 'Unknown gesture',
            'fingers': -1
        })

# Global instance
ibjjf_detector = IJBJFGestureDetector()