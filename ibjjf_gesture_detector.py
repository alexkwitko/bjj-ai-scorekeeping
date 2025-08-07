#!/usr/bin/env python3
"""
IBJJF Referee Gesture Detection Algorithm
Automatically detects and classifies all official IBJJF referee gestures
"""

import cv2
import numpy as np
import mediapipe as mp
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import time

class IJBJFGesture(Enum):
    """Complete list of IBJJF referee gestures"""
    
    # Points-Related Gestures
    POINTS_2 = "2_points"
    POINTS_3 = "3_points" 
    POINTS_4 = "4_points"
    ADVANTAGE = "advantage"
    
    # Start/Stop/Resume Gestures
    START_COMBATE = "start_combate"
    STOP_PAROU = "stop_parou"
    RESUME_SAME_POSITION = "resume_same_position"
    RESUME_STANDING = "resume_standing"
    
    # Penalties and Fouls
    PENALTY_FOUL = "penalty_foul"
    DISQUALIFICATION = "disqualification"
    STALLING = "stalling"
    VERBAL_WARNING = "verbal_warning"
    REPEATED_FOUL = "repeated_foul"
    THIRD_PENALTY_DQ = "third_penalty_dq"
    
    # Out of Bounds/Edge Control
    OUT_OF_BOUNDS_STOP = "out_of_bounds_stop"
    RESET_CENTER = "reset_center"
    OUT_OF_BOUNDS_SUBMISSION = "out_of_bounds_submission"
    
    # Uniform/Hygiene/Match Issues
    FIX_GI_UNIFORM = "fix_gi_uniform"
    STOP_INJURY_BLEEDING = "stop_injury_bleeding"
    ILLEGAL_UNIFORM = "illegal_uniform"
    
    # Victory/Result Declarations
    DECLARE_WINNER = "declare_winner"
    DRAW = "draw"
    VERBAL_TAP = "verbal_tap"
    COACH_PENALTY = "coach_penalty"
    
    # Miscellaneous
    CALL_MEDICS = "call_medics"
    CLOCK_ISSUES = "clock_issues"
    END_OF_MATCH = "end_of_match"
    OVERTIME_GOLDEN_SCORE = "overtime_golden_score"
    
    # Default
    NO_GESTURE = "no_gesture"

@dataclass
class GestureFeatures:
    """Features extracted from pose and hand landmarks for gesture classification"""
    
    # Hand positions and configurations
    left_hand_raised: bool = False
    right_hand_raised: bool = False
    both_hands_raised: bool = False
    
    # Finger counts
    left_fingers: int = 0
    right_fingers: int = 0
    
    # Arm positions
    left_arm_extended_side: bool = False
    right_arm_extended_side: bool = False
    arms_crossed: bool = False
    
    # Hand orientations
    left_palm_down: bool = False
    right_palm_down: bool = False
    
    # Special positions
    pointing_gesture: bool = False
    circular_motion: bool = False
    t_shape: bool = False
    x_shape: bool = False
    
    # Body position
    referee_centered: bool = False
    referee_upright: bool = False
    
    # Temporal features
    gesture_duration: float = 0.0
    gesture_stability: float = 0.0

class IJBJFGestureDetector:
    """Automatically detects and classifies IBJJF referee gestures"""
    
    def __init__(self):
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize detectors
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            model_complexity=1
        )
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.7
        )
        
        # Gesture tracking
        self.gesture_history = []
        self.current_gesture = IJBJFGesture.NO_GESTURE
        self.gesture_confidence = 0.0
        self.gesture_start_time = time.time()
        
        # Thresholds
        self.raised_arm_threshold = 0.4  # Y position threshold for raised arms
        self.extended_arm_threshold = 0.3  # Distance threshold for extended arms
        self.gesture_stability_frames = 5  # Minimum frames for stable gesture
        
    def detect_gesture(self, frame: np.ndarray) -> Dict:
        """Main gesture detection function"""
        if frame is None:
            return self._create_result(IJBJFGesture.NO_GESTURE, 0.0)
        
        # Extract features
        features = self._extract_features(frame)
        if features is None:
            return self._create_result(IJBJFGesture.NO_GESTURE, 0.0)
        
        # Classify gesture
        gesture, confidence = self._classify_gesture(features)
        
        # Update tracking
        self._update_gesture_tracking(gesture, confidence)
        
        return self._create_result(gesture, confidence, features)
    
    def _extract_features(self, frame: np.ndarray) -> Optional[GestureFeatures]:
        """Extract features from frame for gesture classification"""
        try:
            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process hands and pose
            hands_results = self.hands.process(rgb_frame)
            pose_results = self.pose.process(rgb_frame)
            
            features = GestureFeatures()
            
            # Extract hand features
            if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
                features = self._extract_hand_features(hands_results, features, h, w)
            
            # Extract pose features
            if pose_results.pose_landmarks:
                features = self._extract_pose_features(pose_results, features, h, w)
            
            return features
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None
    
    def _extract_hand_features(self, hands_results, features: GestureFeatures, h: int, w: int) -> GestureFeatures:
        """Extract hand-specific features"""
        
        for idx, (hand_landmarks, handedness) in enumerate(zip(hands_results.multi_hand_landmarks, hands_results.multi_handedness)):
            hand_label = handedness.classification[0].label  # 'Left' or 'Right'
            
            # Get wrist and finger positions
            wrist = hand_landmarks.landmark[0]
            wrist_y = wrist.y * h
            
            # Count extended fingers
            finger_count = self._count_fingers(hand_landmarks)
            
            # Check if hand is raised (above shoulder level)
            hand_raised = wrist_y < h * self.raised_arm_threshold
            
            # Check palm orientation
            palm_down = self._is_palm_down(hand_landmarks)
            
            # Update features based on hand side
            if hand_label == 'Left':
                features.left_hand_raised = hand_raised
                features.left_fingers = finger_count
                features.left_palm_down = palm_down
            else:
                features.right_hand_raised = hand_raised
                features.right_fingers = finger_count
                features.right_palm_down = palm_down
        
        # Both hands raised
        features.both_hands_raised = features.left_hand_raised and features.right_hand_raised
        
        return features
    
    def _extract_pose_features(self, pose_results, features: GestureFeatures, h: int, w: int) -> GestureFeatures:
        """Extract pose-specific features"""
        
        landmarks = pose_results.pose_landmarks.landmark
        
        # Key landmarks
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_elbow = landmarks[13]
        right_elbow = landmarks[14]
        left_wrist = landmarks[15]
        right_wrist = landmarks[16]
        
        # Check for extended arms to sides
        features.left_arm_extended_side = self._is_arm_extended_side(left_shoulder, left_elbow, left_wrist, 'left')
        features.right_arm_extended_side = self._is_arm_extended_side(right_shoulder, right_elbow, right_wrist, 'right')
        
        # Check for crossed arms (X formation)
        features.arms_crossed = self._are_arms_crossed(left_wrist, right_wrist, left_shoulder, right_shoulder)
        
        # Check for T-shape (both arms extended horizontally)
        features.t_shape = features.left_arm_extended_side and features.right_arm_extended_side
        
        # Check for X-shape (arms crossed in front)
        features.x_shape = features.arms_crossed
        
        # Check referee position
        features.referee_centered = self._is_referee_centered(left_shoulder, right_shoulder, w)
        features.referee_upright = self._is_referee_upright(landmarks)
        
        return features
    
    def _count_fingers(self, hand_landmarks) -> int:
        """Count extended fingers"""
        finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        finger_pips = [3, 6, 10, 14, 18]
        
        extended_count = 0
        
        for i, (tip, pip) in enumerate(zip(finger_tips, finger_pips)):
            if i == 0:  # Thumb
                if hand_landmarks.landmark[tip].x > hand_landmarks.landmark[pip].x:
                    extended_count += 1
            else:  # Other fingers
                if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
                    extended_count += 1
        
        return extended_count
    
    def _is_palm_down(self, hand_landmarks) -> bool:
        """Check if palm is facing down"""
        # Use middle finger MCP joint orientation
        wrist = hand_landmarks.landmark[0]
        middle_mcp = hand_landmarks.landmark[9]
        
        # If MCP is below wrist, palm is likely down
        return middle_mcp.y > wrist.y
    
    def _is_arm_extended_side(self, shoulder, elbow, wrist, side: str) -> bool:
        """Check if arm is extended to the side"""
        # Calculate arm extension
        shoulder_to_wrist_x = abs(wrist.x - shoulder.x)
        shoulder_to_wrist_y = abs(wrist.y - shoulder.y)
        
        # Arm should be more horizontal than vertical
        horizontal_extension = shoulder_to_wrist_x > self.extended_arm_threshold
        not_too_vertical = shoulder_to_wrist_y < shoulder_to_wrist_x
        
        return horizontal_extension and not_too_vertical
    
    def _are_arms_crossed(self, left_wrist, right_wrist, left_shoulder, right_shoulder) -> bool:
        """Check if arms are crossed in front of body"""
        # Left wrist should be on right side of body and vice versa
        body_center_x = (left_shoulder.x + right_shoulder.x) / 2
        
        left_wrist_right_of_center = left_wrist.x > body_center_x
        right_wrist_left_of_center = right_wrist.x < body_center_x
        
        return left_wrist_right_of_center and right_wrist_left_of_center
    
    def _is_referee_centered(self, left_shoulder, right_shoulder, frame_width: int) -> bool:
        """Check if referee is centered in frame"""
        center_x = (left_shoulder.x + right_shoulder.x) / 2
        frame_center = 0.5
        
        return abs(center_x - frame_center) < 0.2
    
    def _is_referee_upright(self, landmarks) -> bool:
        """Check if referee is in upright position"""
        nose = landmarks[0]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        
        hip_center_y = (left_hip.y + right_hip.y) / 2
        
        # Nose should be above hips
        return nose.y < hip_center_y
    
    def _classify_gesture(self, features: GestureFeatures) -> Tuple[IJBJFGesture, float]:
        """Classify gesture based on extracted features"""
        
        # Points-related gestures (highest priority)
        if features.right_hand_raised or features.left_hand_raised:
            
            # Check for specific finger counts (2, 3, 4 points)
            active_fingers = max(features.left_fingers, features.right_fingers)
            
            if active_fingers == 2:
                return IJBJFGesture.POINTS_2, 0.9
            elif active_fingers == 3:
                return IJBJFGesture.POINTS_3, 0.9
            elif active_fingers == 4:
                return IJBJFGesture.POINTS_4, 0.9
            
            # Note: 1 finger is NOT a valid IBJJF gesture - removed
            
            # Open hand raised (stop)
            if active_fingers == 5:
                return IJBJFGesture.STOP_PAROU, 0.8
        
        # Advantage - arm extended to side, palm down
        if (features.left_arm_extended_side and features.left_palm_down) or \
           (features.right_arm_extended_side and features.right_palm_down):
            return IJBJFGesture.ADVANTAGE, 0.85
        
        # Both arms extended to sides (Stop/Parou or T-shape for overtime)
        if features.t_shape:
            if features.both_hands_raised:
                return IJBJFGesture.STOP_PAROU, 0.9
            else:
                return IJBJFGesture.OVERTIME_GOLDEN_SCORE, 0.8
        
        # Arms crossed (Disqualification or Draw)
        if features.x_shape or features.arms_crossed:
            return IJBJFGesture.DISQUALIFICATION, 0.85
        
        # Both hands raised high (End of match, injury stop)
        if features.both_hands_raised and not features.t_shape:
            return IJBJFGesture.END_OF_MATCH, 0.8
        
        # Start gesture - forward motion (harder to detect without temporal data)
        if features.referee_centered and features.referee_upright and not any([
            features.left_hand_raised, features.right_hand_raised, 
            features.left_arm_extended_side, features.right_arm_extended_side
        ]):
            return IJBJFGesture.START_COMBATE, 0.6
        
        return IJBJFGesture.NO_GESTURE, 0.0
    
    def _update_gesture_tracking(self, gesture: IJBJFGesture, confidence: float):
        """Update gesture tracking for temporal stability"""
        current_time = time.time()
        
        # Add to history
        self.gesture_history.append((gesture, confidence, current_time))
        
        # Keep only recent history
        cutoff_time = current_time - 2.0  # 2 second window
        self.gesture_history = [(g, c, t) for g, c, t in self.gesture_history if t > cutoff_time]
        
        # Update current gesture if stable
        if len(self.gesture_history) >= self.gesture_stability_frames:
            recent_gestures = [g for g, c, t in self.gesture_history[-self.gesture_stability_frames:]]
            
            # Check if same gesture appears consistently
            if all(g == gesture for g in recent_gestures) and gesture != IJBJFGesture.NO_GESTURE:
                if self.current_gesture != gesture:
                    self.current_gesture = gesture
                    self.gesture_start_time = current_time
                    self.gesture_confidence = confidence
    
    def _create_result(self, gesture: IJBJFGesture, confidence: float, features: GestureFeatures = None) -> Dict:
        """Create standardized result dictionary"""
        return {
            'gesture': gesture.value,
            'gesture_enum': gesture,
            'confidence': confidence,
            'stable_gesture': self.current_gesture.value,
            'stable_confidence': self.gesture_confidence,
            'gesture_duration': time.time() - self.gesture_start_time,
            'features': features,
            'timestamp': time.time(),
            'is_scoring_gesture': gesture in [
                IJBJFGesture.POINTS_2, IJBJFGesture.POINTS_3, 
                IJBJFGesture.POINTS_4, IJBJFGesture.ADVANTAGE
            ],
            'is_control_gesture': gesture in [
                IJBJFGesture.START_COMBATE, IJBJFGesture.STOP_PAROU,
                IJBJFGesture.PENALTY_FOUL, IJBJFGesture.DISQUALIFICATION
            ]
        }
    
    def get_gesture_description(self, gesture: IJBJFGesture) -> str:
        """Get human-readable description of gesture"""
        descriptions = {
            IJBJFGesture.POINTS_2: "2 Points - Two fingers raised",
            IJBJFGesture.POINTS_3: "3 Points - Three fingers raised", 
            IJBJFGesture.POINTS_4: "4 Points - Four fingers raised",
            IJBJFGesture.ADVANTAGE: "Advantage - Arm extended to side, palm down",
            IJBJFGesture.START_COMBATE: "Start/Combate - Hand wave from chest outward",
            IJBJFGesture.STOP_PAROU: "Stop/Parou - Raise arm high or both arms to sides",
            IJBJFGesture.PENALTY_FOUL: "Penalty/Foul - One finger pointing up",
            IJBJFGesture.DISQUALIFICATION: "Disqualification - Arms crossed in X",
            IJBJFGesture.STALLING: "Stalling - Circular hand motion",
            IJBJFGesture.END_OF_MATCH: "End of Match - Both hands raised high",
            IJBJFGesture.OVERTIME_GOLDEN_SCORE: "Overtime/Golden Score - T-shape arms",
            IJBJFGesture.DECLARE_WINNER: "Declare Winner - Raising winner's arm",
            IJBJFGesture.NO_GESTURE: "No Gesture Detected"
        }
        
        return descriptions.get(gesture, "Unknown Gesture")

# Global detector instance
ibjjf_detector = IJBJFGestureDetector()