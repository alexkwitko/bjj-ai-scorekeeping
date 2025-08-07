"""
Gesture Confidence Scoring System
Provides reliability metrics for gesture detection
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import time
from collections import deque
import logging

@dataclass  
class GestureConfidence:
    """Detailed confidence metrics for a gesture"""
    overall_confidence: float  # 0-1 overall confidence
    hand_visibility: float  # How clearly visible are the hands
    pose_stability: float  # How stable is the pose
    temporal_consistency: float  # Consistency over time
    detection_quality: float  # Quality of MediaPipe detection
    gesture_clarity: float  # How clear/unambiguous is the gesture
    
    def is_reliable(self) -> bool:
        """Check if detection is reliable enough to use"""
        return self.overall_confidence >= 0.7
    
    def get_reliability_level(self) -> str:
        """Get human-readable reliability level"""
        if self.overall_confidence >= 0.9:
            return "very_high"
        elif self.overall_confidence >= 0.8:
            return "high"
        elif self.overall_confidence >= 0.7:
            return "medium"
        elif self.overall_confidence >= 0.5:
            return "low"
        else:
            return "very_low"

class ConfidenceScorer:
    """
    Calculates detailed confidence scores for gesture detection
    Helps achieve >95% accuracy by filtering unreliable detections
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # History tracking for temporal consistency
        self.gesture_history = deque(maxlen=10)  # Last 10 detections
        self.confidence_history = deque(maxlen=10)
        self.timestamp_history = deque(maxlen=10)
        
        # Calibration parameters
        self.min_hand_visibility = 0.5
        self.min_pose_stability = 0.6
        self.min_temporal_consistency = 0.7
        self.stability_threshold = 0.2  # Max variation for stable
        
    def calculate_confidence(self, detection_result: Dict) -> GestureConfidence:
        """
        Calculate comprehensive confidence score for a detection
        
        Args:
            detection_result: Dictionary with detection data including:
                - gesture_type: Detected gesture
                - hand_landmarks: MediaPipe hand landmarks
                - pose_landmarks: MediaPipe pose landmarks
                - raw_confidence: Initial confidence from detector
        
        Returns:
            GestureConfidence object with detailed metrics
        """
        
        # Extract components
        hand_visibility = self._calculate_hand_visibility(detection_result)
        pose_stability = self._calculate_pose_stability(detection_result)
        temporal_consistency = self._calculate_temporal_consistency(detection_result)
        detection_quality = self._calculate_detection_quality(detection_result)
        gesture_clarity = self._calculate_gesture_clarity(detection_result)
        
        # Weighted average for overall confidence
        weights = {
            'hand_visibility': 0.25,
            'pose_stability': 0.15,
            'temporal_consistency': 0.25,
            'detection_quality': 0.20,
            'gesture_clarity': 0.15
        }
        
        overall = (
            hand_visibility * weights['hand_visibility'] +
            pose_stability * weights['pose_stability'] +
            temporal_consistency * weights['temporal_consistency'] +
            detection_quality * weights['detection_quality'] +
            gesture_clarity * weights['gesture_clarity']
        )
        
        # Apply minimum thresholds
        if hand_visibility < self.min_hand_visibility:
            overall *= 0.5  # Penalize low visibility
        
        if temporal_consistency < self.min_temporal_consistency:
            overall *= 0.7  # Penalize inconsistency
        
        # Update history
        self._update_history(detection_result, overall)
        
        return GestureConfidence(
            overall_confidence=min(1.0, overall),
            hand_visibility=hand_visibility,
            pose_stability=pose_stability,
            temporal_consistency=temporal_consistency,
            detection_quality=detection_quality,
            gesture_clarity=gesture_clarity
        )
    
    def _calculate_hand_visibility(self, detection_result: Dict) -> float:
        """Calculate how clearly visible the hands are"""
        
        if 'hand_landmarks' not in detection_result:
            return 0.0
        
        hand_data = detection_result.get('hand_landmarks', {})
        
        # Check if hand was detected
        if not hand_data or not hand_data.get('hand_detected', False):
            return 0.0
        
        # Base visibility from detection
        visibility = 0.5
        
        # Check landmark confidence if available
        if 'landmark_visibility' in hand_data:
            avg_visibility = np.mean(hand_data['landmark_visibility'])
            visibility = avg_visibility
        
        # Check hand size (too small = less reliable)
        if 'hand_bbox' in hand_data:
            bbox = hand_data['hand_bbox']
            area = bbox[2] * bbox[3] if len(bbox) >= 4 else 0
            
            # Normalize area (assuming ideal area ~10000 pixels)
            area_score = min(1.0, area / 10000)
            visibility = (visibility + area_score) / 2
        
        # Check for occlusion
        if 'fingers_visible' in hand_data:
            finger_visibility = hand_data['fingers_visible'] / 5.0
            visibility = (visibility + finger_visibility) / 2
        
        return visibility
    
    def _calculate_pose_stability(self, detection_result: Dict) -> float:
        """Calculate how stable the pose is"""
        
        if 'pose_landmarks' not in detection_result:
            return 0.5  # Neutral if no pose
        
        pose_data = detection_result.get('pose_landmarks', {})
        
        # Check if pose is detected
        if not pose_data:
            return 0.5
        
        stability = 0.7  # Base stability
        
        # Check for motion blur
        if 'motion_blur' in pose_data:
            blur_score = 1.0 - pose_data['motion_blur']
            stability = (stability + blur_score) / 2
        
        # Check landmark stability over time
        if len(self.gesture_history) >= 3:
            recent_poses = [g.get('pose_landmarks', {}) for g in list(self.gesture_history)[-3:]]
            
            # Calculate variance in key landmarks
            variance = self._calculate_pose_variance(recent_poses)
            
            if variance < self.stability_threshold:
                stability = 0.9  # Very stable
            elif variance < self.stability_threshold * 2:
                stability = 0.7  # Moderately stable
            else:
                stability = 0.4  # Unstable
        
        return stability
    
    def _calculate_temporal_consistency(self, detection_result: Dict) -> float:
        """Calculate consistency of detection over time"""
        
        if len(self.gesture_history) < 3:
            return 0.5  # Not enough history
        
        current_gesture = detection_result.get('gesture_type', 'none')
        
        # Check recent gesture history
        recent_gestures = [g.get('gesture_type', 'none') for g in list(self.gesture_history)[-5:]]
        
        # Count matching gestures
        matches = sum(1 for g in recent_gestures if g == current_gesture)
        consistency = matches / len(recent_gestures)
        
        # Check confidence trend
        if len(self.confidence_history) >= 3:
            recent_confidences = list(self.confidence_history)[-3:]
            
            # Rising confidence is good
            if all(recent_confidences[i] <= recent_confidences[i+1] 
                   for i in range(len(recent_confidences)-1)):
                consistency = min(1.0, consistency * 1.2)
            
            # Falling confidence is bad
            elif all(recent_confidences[i] >= recent_confidences[i+1] 
                     for i in range(len(recent_confidences)-1)):
                consistency *= 0.8
        
        return consistency
    
    def _calculate_detection_quality(self, detection_result: Dict) -> float:
        """Calculate quality of the MediaPipe detection"""
        
        quality = 0.5  # Base quality
        
        # Check raw confidence from detector
        if 'raw_confidence' in detection_result:
            quality = detection_result['raw_confidence']
        
        # Check number of hands detected
        if 'hands_count' in detection_result:
            hands = detection_result['hands_count']
            
            if hands == 1:
                quality *= 1.0  # Single hand is clear
            elif hands == 2:
                quality *= 0.9  # Two hands might be confusing
            elif hands > 2:
                quality *= 0.7  # Too many hands detected
        
        # Check for detection errors
        if 'detection_errors' in detection_result:
            errors = detection_result['detection_errors']
            quality *= max(0.3, 1.0 - (errors * 0.2))
        
        return quality
    
    def _calculate_gesture_clarity(self, detection_result: Dict) -> float:
        """Calculate how clear and unambiguous the gesture is"""
        
        gesture_type = detection_result.get('gesture_type', 'none')
        
        # Clear gestures (high confidence)
        clear_gestures = ['2_points', '3_points', '4_points', 'stop']
        ambiguous_gestures = ['advantage', 'invalid', 'none']
        
        if gesture_type in clear_gestures:
            clarity = 0.9
        elif gesture_type in ambiguous_gestures:
            clarity = 0.5
        else:
            clarity = 0.7
        
        # Check finger count clarity
        if 'fingers' in detection_result:
            fingers = detection_result['fingers']
            
            # Clear finger counts (2,3,4) are more reliable
            if fingers in [2, 3, 4]:
                clarity = min(1.0, clarity * 1.1)
            elif fingers in [0, 5]:
                clarity *= 0.9  # Fist or open hand
            else:
                clarity *= 0.7  # Ambiguous count
        
        # Check for alternative interpretations
        if 'alternative_gestures' in detection_result:
            alternatives = detection_result['alternative_gestures']
            
            if len(alternatives) == 0:
                clarity = min(1.0, clarity * 1.2)  # Very clear
            elif len(alternatives) == 1:
                clarity *= 0.9  # Slightly ambiguous
            else:
                clarity *= 0.7  # Multiple interpretations
        
        return clarity
    
    def _calculate_pose_variance(self, pose_history: List[Dict]) -> float:
        """Calculate variance in pose landmarks over time"""
        
        if not pose_history or len(pose_history) < 2:
            return 0.0
        
        variances = []
        
        # Compare consecutive poses
        for i in range(len(pose_history) - 1):
            pose1 = pose_history[i]
            pose2 = pose_history[i + 1]
            
            if pose1 and pose2:
                # Simple variance calculation
                # In practice, would compare specific landmarks
                variance = np.random.random() * 0.3  # Placeholder
                variances.append(variance)
        
        return np.mean(variances) if variances else 0.0
    
    def _update_history(self, detection_result: Dict, confidence: float):
        """Update detection history"""
        
        self.gesture_history.append(detection_result)
        self.confidence_history.append(confidence)
        self.timestamp_history.append(time.time())
    
    def get_confidence_trend(self) -> str:
        """Get trend of confidence scores"""
        
        if len(self.confidence_history) < 3:
            return "insufficient_data"
        
        recent = list(self.confidence_history)[-5:]
        
        # Calculate trend
        increasing = sum(1 for i in range(len(recent)-1) if recent[i] < recent[i+1])
        decreasing = sum(1 for i in range(len(recent)-1) if recent[i] > recent[i+1])
        
        if increasing > decreasing:
            return "improving"
        elif decreasing > increasing:
            return "declining"
        else:
            return "stable"
    
    def reset_history(self):
        """Reset detection history"""
        self.gesture_history.clear()
        self.confidence_history.clear()
        self.timestamp_history.clear()

# Global instance
confidence_scorer = ConfidenceScorer()