"""
Improved Gesture Recognition System for BJJ AI Scorekeeping
Addresses finger counting accuracy, hand orientation, and gesture confirmation
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import time
from collections import deque
import logging

class HandOrientation(Enum):
    """Hand orientation types"""
    PALM_FACING = "palm_facing"
    SIDE_VIEW = "side_view" 
    BACK_OF_HAND = "back_of_hand"
    UNKNOWN = "unknown"

class GestureConfidence(Enum):
    """Confidence levels for gesture recognition"""
    HIGH = "high"      # >0.8
    MEDIUM = "medium"  # 0.5-0.8
    LOW = "low"        # 0.3-0.5
    VERY_LOW = "very_low"  # <0.3

@dataclass
class FingerState:
    """State of individual finger"""
    extended: bool
    confidence: float
    tip_position: Optional[Tuple[int, int]]
    landmarks_visible: bool

@dataclass
class HandGesture:
    """Complete hand gesture information"""
    finger_count: int
    orientation: HandOrientation
    confidence: GestureConfidence
    finger_states: Dict[str, FingerState]
    hand_center: Optional[Tuple[int, int]]
    hand_size: float
    timestamp: float
    gesture_name: str

class ImprovedGestureRecognition:
    """
    Enhanced gesture recognition with improved finger counting and orientation detection
    """
    
    def __init__(self):
        # Initialize MediaPipe
        try:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,  # Both referee hands
                min_detection_confidence=0.7,
                min_tracking_confidence=0.6
            )
            self.mp_available = True
        except Exception as e:
            logging.error(f"MediaPipe initialization failed: {e}")
            self.mp_available = False
        
        # Finger landmark mappings
        self.finger_landmarks = {
            'thumb': [
                self.mp_hands.HandLandmark.THUMB_MCP,
                self.mp_hands.HandLandmark.THUMB_IP,
                self.mp_hands.HandLandmark.THUMB_TIP
            ],
            'index': [
                self.mp_hands.HandLandmark.INDEX_FINGER_MCP,
                self.mp_hands.HandLandmark.INDEX_FINGER_PIP,
                self.mp_hands.HandLandmark.INDEX_FINGER_DIP,
                self.mp_hands.HandLandmark.INDEX_FINGER_TIP
            ],
            'middle': [
                self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP,
                self.mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
                self.mp_hands.HandLandmark.MIDDLE_FINGER_DIP,
                self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP
            ],
            'ring': [
                self.mp_hands.HandLandmark.RING_FINGER_MCP,
                self.mp_hands.HandLandmark.RING_FINGER_PIP,
                self.mp_hands.HandLandmark.RING_FINGER_DIP,
                self.mp_hands.HandLandmark.RING_FINGER_TIP
            ],
            'pinky': [
                self.mp_hands.HandLandmark.PINKY_MCP,
                self.mp_hands.HandLandmark.PINKY_PIP,
                self.mp_hands.HandLandmark.PINKY_DIP,
                self.mp_hands.HandLandmark.PINKY_TIP
            ]
        }
        
        # Gesture confirmation system
        self.gesture_history = deque(maxlen=10)  # Last 10 gestures
        self.confirmation_threshold = 0.7
        self.min_confirmation_frames = 3
        
        # Performance tracking
        self.processing_times = []
        self.error_count = 0
        self.frame_count = 0
        
        # Lighting adaptation
        self.adaptive_thresholds = True
        self.brightness_history = deque(maxlen=30)
        
        self.logger = logging.getLogger(__name__)
    
    def detect_gestures(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Main function to detect gestures with improved accuracy
        """
        if not self.mp_available:
            return self._get_error_result("MediaPipe not available")
        
        start_time = time.time()
        self.frame_count += 1
        
        try:
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Track brightness for adaptive thresholds
            self._update_brightness_tracking(frame)
            
            # Process hands
            results = self.hands.process(rgb_frame)
            
            if not results.multi_hand_landmarks:
                return self._get_no_hands_result()
            
            # Analyze each detected hand
            detected_gestures = []
            
            for hand_idx, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                # Determine hand orientation
                orientation = self._detect_hand_orientation(hand_landmarks, frame.shape)
                
                # Count fingers with orientation-aware logic
                finger_states = self._analyze_fingers(hand_landmarks, orientation)
                finger_count = sum(1 for state in finger_states.values() if state.extended)
                
                # Calculate overall confidence
                confidence_score = self._calculate_gesture_confidence(
                    finger_states, orientation, hand_landmarks
                )
                confidence_level = self._get_confidence_level(confidence_score)
                
                # Get hand center and size
                hand_center = self._get_hand_center(hand_landmarks, frame.shape)
                hand_size = self._calculate_hand_size(hand_landmarks, frame.shape)
                
                # Determine gesture name
                gesture_name = self._classify_gesture(finger_count, finger_states)
                
                # Create gesture object
                gesture = HandGesture(
                    finger_count=finger_count,
                    orientation=orientation,
                    confidence=confidence_level,
                    finger_states=finger_states,
                    hand_center=hand_center,
                    hand_size=hand_size,
                    timestamp=time.time(),
                    gesture_name=gesture_name
                )
                
                detected_gestures.append({
                    'hand_index': hand_idx,
                    'hand_side': handedness.classification[0].label,
                    'gesture': gesture,
                    'raw_confidence': confidence_score
                })
            
            # Apply temporal filtering
            confirmed_gestures = self._apply_temporal_filtering(detected_gestures)
            
            # Track performance
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            if len(self.processing_times) > 100:
                self.processing_times.pop(0)
            
            return {
                'success': True,
                'gestures': confirmed_gestures,
                'frame_info': {
                    'timestamp': time.time(),
                    'processing_time_ms': processing_time * 1000,
                    'hands_detected': len(detected_gestures),
                    'frame_size': frame.shape[:2]
                }
            }
            
        except Exception as e:
            self.error_count += 1
            self.logger.error(f"Gesture detection error: {e}")
            return self._get_error_result(str(e))
    
    def _detect_hand_orientation(self, hand_landmarks, frame_shape) -> HandOrientation:
        """
        Detect hand orientation to improve finger counting accuracy
        """
        try:
            landmarks = hand_landmarks.landmark
            
            # Get key landmarks
            wrist = landmarks[self.mp_hands.HandLandmark.WRIST]
            middle_mcp = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
            middle_tip = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            thumb_tip = landmarks[self.mp_hands.HandLandmark.THUMB_TIP]
            pinky_mcp = landmarks[self.mp_hands.HandLandmark.PINKY_MCP]
            
            # Calculate vectors
            palm_vector = np.array([middle_mcp.x - wrist.x, middle_mcp.y - wrist.y, middle_mcp.z - wrist.z])
            finger_vector = np.array([middle_tip.x - middle_mcp.x, middle_tip.y - middle_mcp.y, middle_tip.z - middle_mcp.z])\n            thumb_vector = np.array([thumb_tip.x - wrist.x, thumb_tip.y - wrist.y, thumb_tip.z - wrist.z])\n            \n            # Analyze z-coordinates for depth\n            z_variance = np.var([landmark.z for landmark in landmarks])\n            \n            # Check palm facing camera (low z variance, fingers extended upward)\n            if z_variance < 0.01 and finger_vector[1] < -0.05:  # Fingers pointing up\n                return HandOrientation.PALM_FACING\n            \n            # Check side view (high z variance, thumb visible to side)\n            elif z_variance > 0.02:\n                # Check thumb position relative to other fingers\n                thumb_side_distance = abs(thumb_tip.x - middle_mcp.x)\n                if thumb_side_distance > 0.1:\n                    return HandOrientation.SIDE_VIEW\n            \n            # Check back of hand (fingers pointing down or away)\n            elif finger_vector[1] > 0.05:  # Fingers pointing down/away\n                return HandOrientation.BACK_OF_HAND\n            \n            return HandOrientation.UNKNOWN
n            \n        except Exception as e:\n            self.logger.error(f\"Hand orientation detection error: {e}\")\n            return HandOrientation.UNKNOWN\n    \n    def _analyze_fingers(self, hand_landmarks, orientation: HandOrientation) -> Dict[str, FingerState]:\n        \"\"\"Analyze individual finger states with orientation awareness\"\"\"\n        finger_states = {}\n        landmarks = hand_landmarks.landmark\n        \n        try:\n            for finger_name, landmark_indices in self.finger_landmarks.items():\n                # Get finger landmarks\n                finger_landmarks = [landmarks[idx] for idx in landmark_indices]\n                \n                # Check landmark visibility\n                landmarks_visible = all(lm.visibility > 0.5 if hasattr(lm, 'visibility') \n                                      else True for lm in finger_landmarks)\n                \n                # Determine if finger is extended based on orientation\n                extended, confidence = self._is_finger_extended(\n                    finger_landmarks, finger_name, orientation\n                )\n                \n                # Get tip position\n                tip_landmark = finger_landmarks[-1]  # Last landmark is tip\n                tip_position = (tip_landmark.x, tip_landmark.y)\n                \n                finger_states[finger_name] = FingerState(\n                    extended=extended,\n                    confidence=confidence,\n                    tip_position=tip_position,\n                    landmarks_visible=landmarks_visible\n                )\n            \n            return finger_states\n            \n        except Exception as e:\n            self.logger.error(f\"Finger analysis error: {e}\")\n            return {name: FingerState(False, 0.0, None, False) \n                   for name in self.finger_landmarks.keys()}\n    \n    def _is_finger_extended(self, finger_landmarks: List, finger_name: str, \n                           orientation: HandOrientation) -> Tuple[bool, float]:\n        \"\"\"Determine if finger is extended with orientation-specific logic\"\"\"\n        try:\n            if len(finger_landmarks) < 2:\n                return False, 0.0\n            \n            # Get base and tip positions\n            base = finger_landmarks[0] if len(finger_landmarks) > 2 else finger_landmarks[0]\n            tip = finger_landmarks[-1]\n            \n            # Special handling for thumb\n            if finger_name == 'thumb':\n                return self._is_thumb_extended(finger_landmarks, orientation)\n            \n            # Calculate extension based on orientation\n            if orientation == HandOrientation.PALM_FACING:\n                # Palm facing: extended fingers have tip above base\n                extension = base.y - tip.y  # Y decreases upward in image coordinates\n                confidence = min(abs(extension) * 10, 1.0)\n                return extension > 0.02, confidence\n                \n            elif orientation == HandOrientation.SIDE_VIEW:\n                # Side view: use distance from base and angle\n                distance = np.sqrt((tip.x - base.x)**2 + (tip.y - base.y)**2)\n                confidence = min(distance * 5, 1.0)\n                return distance > 0.05, confidence\n                \n            elif orientation == HandOrientation.BACK_OF_HAND:\n                # Back of hand: extended fingers have tip below base\n                extension = tip.y - base.y\n                confidence = min(abs(extension) * 10, 1.0)\n                return extension > 0.02, confidence\n                \n            else:\n                # Unknown orientation: use general distance-based method\n                distance = np.sqrt((tip.x - base.x)**2 + (tip.y - base.y)**2)\n                confidence = min(distance * 3, 1.0)\n                return distance > 0.08, confidence\n            \n        except Exception as e:\n            self.logger.error(f\"Finger extension analysis error: {e}\")\n            return False, 0.0\n    \n    def _is_thumb_extended(self, thumb_landmarks: List, \n                          orientation: HandOrientation) -> Tuple[bool, float]:\n        \"\"\"Special logic for thumb extension detection\"\"\"\n        try:\n            if len(thumb_landmarks) < 3:\n                return False, 0.0\n            \n            mcp, ip, tip = thumb_landmarks\n            \n            # Calculate thumb angle\n            vec1 = np.array([ip.x - mcp.x, ip.y - mcp.y])\n            vec2 = np.array([tip.x - ip.x, tip.y - ip.y])\n            \n            # Calculate angle between segments\n            cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-6)\n            angle = np.arccos(np.clip(cos_angle, -1, 1))\n            \n            # Thumb is extended when angle is small (segments aligned)\n            if orientation == HandOrientation.PALM_FACING:\n                # Palm facing: thumb extends to the side\n                side_distance = abs(tip.x - mcp.x)\n                confidence = min(side_distance * 5, 1.0)\n                return side_distance > 0.05 and angle < np.pi/3, confidence\n            else:\n                # Other orientations: use angle-based detection\n                confidence = 1.0 - (angle / np.pi)\n                return angle < np.pi/2, confidence\n            \n        except Exception as e:\n            self.logger.error(f\"Thumb extension analysis error: {e}\")\n            return False, 0.0\n    \n    def _calculate_gesture_confidence(self, finger_states: Dict[str, FingerState], \n                                    orientation: HandOrientation, \n                                    hand_landmarks) -> float:\n        \"\"\"Calculate overall confidence in gesture detection\"\"\"\n        try:\n            # Base confidence from finger detection\n            finger_confidences = [state.confidence for state in finger_states.values()]\n            avg_finger_confidence = np.mean(finger_confidences) if finger_confidences else 0.0\n            \n            # Orientation confidence\n            orientation_confidence = {\n                HandOrientation.PALM_FACING: 0.9,\n                HandOrientation.SIDE_VIEW: 0.7,\n                HandOrientation.BACK_OF_HAND: 0.6,\n                HandOrientation.UNKNOWN: 0.3\n            }.get(orientation, 0.3)\n            \n            # Landmark visibility confidence\n            visible_landmarks = sum(1 for state in finger_states.values() \n                                  if state.landmarks_visible)\n            visibility_confidence = visible_landmarks / len(finger_states)\n            \n            # Lighting condition adjustment\n            lighting_confidence = self._get_lighting_confidence()\n            \n            # Combined confidence\n            combined_confidence = (\n                avg_finger_confidence * 0.4 +\n                orientation_confidence * 0.3 +\n                visibility_confidence * 0.2 +\n                lighting_confidence * 0.1\n            )\n            \n            return min(combined_confidence, 1.0)\n            \n        except Exception as e:\n            self.logger.error(f\"Confidence calculation error: {e}\")\n            return 0.0\n    \n    def _get_confidence_level(self, confidence_score: float) -> GestureConfidence:\n        \"\"\"Convert confidence score to level\"\"\"\n        if confidence_score > 0.8:\n            return GestureConfidence.HIGH\n        elif confidence_score > 0.5:\n            return GestureConfidence.MEDIUM\n        elif confidence_score > 0.3:\n            return GestureConfidence.LOW\n        else:\n            return GestureConfidence.VERY_LOW\n    \n    def _classify_gesture(self, finger_count: int, finger_states: Dict[str, FingerState]) -> str:\n        \"\"\"Classify gesture based on finger count and pattern\"\"\"\n        # Basic number gestures\n        number_names = {\n            0: \"closed_fist\",\n            1: \"one\", \n            2: \"two\",\n            3: \"three\",\n            4: \"four\",\n            5: \"open_hand\"\n        }\n        \n        base_name = number_names.get(finger_count, f\"{finger_count}_fingers\")\n        \n        # Check for specific gesture patterns\n        if finger_count == 1 and finger_states['index'].extended:\n            return \"pointing\"\n        elif finger_count == 2 and finger_states['index'].extended and finger_states['middle'].extended:\n            return \"peace_sign\"\n        elif finger_count == 3 and finger_states['thumb'].extended and finger_states['index'].extended and finger_states['middle'].extended:\n            return \"three_points\"\n        \n        return base_name\n    \n    def _apply_temporal_filtering(self, current_gestures: List[Dict]) -> List[Dict]:\n        \"\"\"Apply temporal filtering for gesture confirmation\"\"\"\n        # Add current gestures to history\n        self.gesture_history.append(current_gestures)\n        \n        if len(self.gesture_history) < self.min_confirmation_frames:\n            return current_gestures  # Not enough history\n        \n        # Filter gestures that appear consistently\n        confirmed_gestures = []\n        \n        for current_gesture in current_gestures:\n            hand_side = current_gesture['hand_side']\n            finger_count = current_gesture['gesture'].finger_count\n            \n            # Count consistent detections in recent history\n            consistent_count = 0\n            for historical_frame in list(self.gesture_history)[-self.min_confirmation_frames:]:\n                for historical_gesture in historical_frame:\n                    if (historical_gesture['hand_side'] == hand_side and \n                        historical_gesture['gesture'].finger_count == finger_count):\n                        consistent_count += 1\n                        break\n            \n            # Confirm gesture if it appears in majority of recent frames\n            consistency_ratio = consistent_count / self.min_confirmation_frames\n            if consistency_ratio >= self.confirmation_threshold:\n                current_gesture['confirmed'] = True\n                current_gesture['consistency'] = consistency_ratio\n                confirmed_gestures.append(current_gesture)\n            else:\n                current_gesture['confirmed'] = False\n                current_gesture['consistency'] = consistency_ratio\n                confirmed_gestures.append(current_gesture)  # Include but mark as unconfirmed\n        \n        return confirmed_gestures\n    \n    def _get_hand_center(self, hand_landmarks, frame_shape) -> Tuple[int, int]:\n        \"\"\"Calculate hand center position\"\"\"\n        try:\n            landmarks = hand_landmarks.landmark\n            avg_x = np.mean([lm.x for lm in landmarks])\n            avg_y = np.mean([lm.y for lm in landmarks])\n            \n            # Convert to pixel coordinates\n            h, w = frame_shape[:2]\n            center_x = int(avg_x * w)\n            center_y = int(avg_y * h)\n            \n            return (center_x, center_y)\n            \n        except Exception as e:\n            self.logger.error(f\"Hand center calculation error: {e}\")\n            return (0, 0)\n    \n    def _calculate_hand_size(self, hand_landmarks, frame_shape) -> float:\n        \"\"\"Calculate hand size for normalization\"\"\"\n        try:\n            landmarks = hand_landmarks.landmark\n            \n            # Use distance between wrist and middle finger tip\n            wrist = landmarks[self.mp_hands.HandLandmark.WRIST]\n            middle_tip = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]\n            \n            distance = np.sqrt(\n                (middle_tip.x - wrist.x)**2 + \n                (middle_tip.y - wrist.y)**2\n            )\n            \n            return distance\n            \n        except Exception as e:\n            self.logger.error(f\"Hand size calculation error: {e}\")\n            return 0.1  # Default size\n    \n    def _update_brightness_tracking(self, frame: np.ndarray):\n        \"\"\"Track frame brightness for adaptive thresholds\"\"\"\n        if self.adaptive_thresholds:\n            try:\n                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)\n                avg_brightness = np.mean(gray)\n                self.brightness_history.append(avg_brightness)\n            except Exception as e:\n                self.logger.error(f\"Brightness tracking error: {e}\")\n    \n    def _get_lighting_confidence(self) -> float:\n        \"\"\"Get confidence adjustment based on lighting conditions\"\"\"\n        if not self.brightness_history:\n            return 0.5\n        \n        try:\n            avg_brightness = np.mean(self.brightness_history)\n            \n            # Optimal brightness range\n            if 80 <= avg_brightness <= 180:\n                return 1.0\n            elif 60 <= avg_brightness <= 200:\n                return 0.8\n            elif 40 <= avg_brightness <= 220:\n                return 0.6\n            else:\n                return 0.4  # Very poor lighting\n                \n        except Exception:\n            return 0.5\n    \n    def _get_error_result(self, error_message: str) -> Dict[str, Any]:\n        \"\"\"Return error result structure\"\"\"\n        return {\n            'success': False,\n            'error': error_message,\n            'gestures': [],\n            'frame_info': {\n                'timestamp': time.time(),\n                'error_count': self.error_count,\n                'frame_count': self.frame_count\n            }\n        }\n    \n    def _get_no_hands_result(self) -> Dict[str, Any]:\n        \"\"\"Return result when no hands are detected\"\"\"\n        return {\n            'success': True,\n            'gestures': [],\n            'frame_info': {\n                'timestamp': time.time(),\n                'hands_detected': 0,\n                'message': 'No hands detected in frame'\n            }\n        }\n    \n    def get_system_status(self) -> Dict[str, Any]:\n        \"\"\"Get system performance and status information\"\"\"\n        avg_processing_time = (np.mean(self.processing_times) if self.processing_times else 0.0)\n        \n        return {\n            'mediapipe_available': self.mp_available,\n            'frames_processed': self.frame_count,\n            'errors': self.error_count,\n            'error_rate': self.error_count / max(self.frame_count, 1),\n            'avg_processing_time_ms': avg_processing_time * 1000,\n            'fps_estimate': 1.0 / avg_processing_time if avg_processing_time > 0 else 0.0,\n            'adaptive_thresholds_enabled': self.adaptive_thresholds,\n            'current_brightness': np.mean(self.brightness_history) if self.brightness_history else None,\n            'gesture_history_size': len(self.gesture_history),\n            'system_healthy': self.error_count < 10\n        }


# Global gesture recognition instance
improved_gesture_recognition = None

def initialize_gesture_recognition():
    \"\"\"Initialize the improved gesture recognition system\"\"\"
    global improved_gesture_recognition\n    improved_gesture_recognition = ImprovedGestureRecognition()\n    return improved_gesture_recognition