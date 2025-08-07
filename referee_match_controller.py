#!/usr/bin/env python3
"""
Complete Referee-Based Match Control System
Detects referee gestures to control match timer and detect submissions
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, List, Tuple, Optional, Callable
import math
from collections import deque
import json
import os
import time

class RefereeMatchController:
    """Complete referee gesture-based match control system"""
    
    def __init__(self, gesture_database_path="referee_gestures/data/gesture_database.json"):
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        
        # Initialize MediaPipe with optimal settings
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        
        # Load gesture patterns
        self.gesture_patterns = self._create_gesture_patterns()
        
        # Detection history
        self.gesture_history = deque(maxlen=90)  # 3 seconds at 30fps
        self.referee_detection_history = deque(maxlen=30)  # 1 second
        
        # Match state
        self.match_state = {
            'is_fighting': False,
            'timer_running': True,
            'last_gesture': 'none',
            'last_gesture_time': 0,
            'referee_confidence': 0.0
        }
        
        # Timer callbacks
        self.timer_callbacks = {
            'start_timer': None,
            'stop_timer': None,
            'pause_timer': None,
            'resume_timer': None
        }
    
    def _create_gesture_patterns(self) -> Dict:
        """Create referee gesture recognition patterns"""
        return {
            'combat_start': {
                'arm_positions': {
                    'left_extended': True,
                    'right_extended': True,
                    'arms_apart': True
                },
                'confidence_threshold': 0.75,
                'timer_action': 'resume'
            },
            'combat_stop': {
                'arm_positions': {
                    'both_hands_up': True,
                    'stop_gesture': True
                },
                'confidence_threshold': 0.8,
                'timer_action': 'pause'
            },
            'submission_stop': {
                'arm_positions': {
                    'separation_gesture': True,
                    'urgent_movement': True
                },
                'confidence_threshold': 0.85,
                'timer_action': 'stop'
            },
            'belt_adjustment': {
                'arm_positions': {
                    'pointing_down': True
                },
                'confidence_threshold': 0.7,
                'timer_action': 'pause'
            },
            'timer_restart': {
                'arm_positions': {
                    'forward_motion': True
                },
                'confidence_threshold': 0.75,
                'timer_action': 'resume'
            }
        }
    
    def set_timer_callbacks(self, callbacks: Dict[str, Callable]):
        """Set timer control callback functions"""
        for callback_name, callback_func in callbacks.items():
            if callback_name in self.timer_callbacks:
                self.timer_callbacks[callback_name] = callback_func
    
    def analyze_frame(self, frame: np.ndarray) -> Dict:
        """Main function to analyze referee gestures and control match"""
        try:
            current_time = time.time()
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Get MediaPipe results
            pose_results = self.pose.process(rgb_frame)
            hand_results = self.hands.process(rgb_frame)
            
            # Initialize result
            result = {
                'referee_detected': False,
                'gesture_detected': 'none',
                'gesture_confidence': 0.0,
                'timer_action': 'none',
                'match_action': 'none',
                'should_stop_timer': False,
                'should_start_timer': False,
                'should_pause_timer': False,
                'should_resume_timer': False
            }
            
            if not pose_results.pose_landmarks:
                return result
            
            # Detect referee
            referee_detection = self._detect_referee(pose_results, frame)
            if not referee_detection['is_referee']:
                return result
            
            result['referee_detected'] = True
            
            # Classify gesture
            gesture = self._classify_gesture(pose_results, hand_results)
            result.update(gesture)
            
            # Determine actions
            if gesture['gesture_confidence'] > 0.7:
                actions = self._determine_actions(gesture['gesture_type'], current_time)
                result.update(actions)
                
                # Execute timer control
                self._execute_timer_control(actions)
            
            return result
            
        except Exception as e:
            return {
                'error': str(e),
                'referee_detected': False,
                'gesture_detected': 'error'
            }
    
    def _detect_referee(self, pose_results, frame: np.ndarray) -> Dict:
        """Detect if person in frame is the referee"""
        try:
            landmarks = pose_results.pose_landmarks.landmark
            
            # Check standing position
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
            left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
            right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]
            
            avg_hip_y = (left_hip.y + right_hip.y) / 2
            avg_knee_y = (left_knee.y + right_knee.y) / 2
            
            is_standing = avg_knee_y > avg_hip_y
            
            # Check central position
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            center_x = (left_shoulder.x + right_shoulder.x) / 2
            
            is_central = 0.2 < center_x < 0.8
            
            # Check authoritative posture
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            
            arms_active = (abs(left_wrist.x - left_shoulder.x) > 0.1 or 
                          abs(right_wrist.x - right_shoulder.x) > 0.1)
            
            confidence = 0.0
            if is_standing:
                confidence += 0.4
            if is_central:
                confidence += 0.3
            if arms_active:
                confidence += 0.3
            
            return {
                'is_referee': confidence > 0.6,
                'confidence': confidence
            }
            
        except Exception as e:
            return {'is_referee': False, 'confidence': 0.0}
    
    def _classify_gesture(self, pose_results, hand_results) -> Dict:
        """Classify referee gesture"""
        try:
            landmarks = pose_results.pose_landmarks.landmark
            
            # Get key points
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            
            gesture_type = 'none'
            confidence = 0.0
            
            # Combat start - both arms extended horizontally
            if (left_wrist.x < left_shoulder.x - 0.15 and 
                right_wrist.x > right_shoulder.x + 0.15 and
                abs(left_wrist.y - right_wrist.y) < 0.1):
                
                gesture_type = 'combat_start'
                confidence = 0.85
            
            # Combat stop - both hands raised
            elif (left_wrist.y < left_shoulder.y - 0.2 and 
                  right_wrist.y < right_shoulder.y - 0.2 and
                  abs(left_wrist.x - left_shoulder.x) < 0.15):
                
                gesture_type = 'combat_stop'
                confidence = 0.9
            
            # Submission stop - arms moving apart/down
            elif (left_wrist.y > left_shoulder.y + 0.1 and 
                  right_wrist.y > right_shoulder.y + 0.1):
                
                gesture_type = 'submission_stop'
                confidence = 0.8
            
            # Belt adjustment - pointing down
            elif (min(left_wrist.y, right_wrist.y) > max(left_shoulder.y, right_shoulder.y) + 0.1):
                gesture_type = 'belt_adjustment'
                confidence = 0.7
            
            # Timer restart - forward motion
            elif (abs(left_wrist.x - right_wrist.x) > 0.3 and
                  abs(left_wrist.y - right_wrist.y) < 0.15):
                
                gesture_type = 'timer_restart'
                confidence = 0.75
            
            return {
                'gesture_type': gesture_type,
                'gesture_confidence': confidence
            }
            
        except Exception as e:
            return {
                'gesture_type': 'error',
                'gesture_confidence': 0.0
            }
    
    def _determine_actions(self, gesture_type: str, current_time: float) -> Dict:
        """Determine what actions to take based on gesture"""
        actions = {
            'timer_action': 'none',
            'match_action': 'none',
            'should_stop_timer': False,
            'should_start_timer': False,
            'should_pause_timer': False,
            'should_resume_timer': False
        }
        
        # Prevent rapid repeated actions
        if current_time - self.match_state['last_gesture_time'] < 2.0:
            return actions
        
        if gesture_type == 'combat_start':
            actions.update({
                'timer_action': 'resume',
                'match_action': 'start_fighting',
                'should_resume_timer': True
            })
            
        elif gesture_type == 'combat_stop':
            actions.update({
                'timer_action': 'pause',
                'match_action': 'stop_fighting',
                'should_pause_timer': True
            })
            
        elif gesture_type == 'submission_stop':
            actions.update({
                'timer_action': 'stop',
                'match_action': 'submission_finish',
                'should_stop_timer': True
            })
            
        elif gesture_type == 'belt_adjustment':
            actions.update({
                'timer_action': 'pause',
                'match_action': 'adjustment_break',
                'should_pause_timer': True
            })
            
        elif gesture_type == 'timer_restart':
            actions.update({
                'timer_action': 'resume',
                'match_action': 'continue_fighting',
                'should_resume_timer': True
            })
        
        return actions
    
    def _execute_timer_control(self, actions: Dict):
        """Execute timer control based on detected actions"""
        try:
            if actions['should_stop_timer'] and self.timer_callbacks['stop_timer']:
                self.timer_callbacks['stop_timer']()
                
            elif actions['should_pause_timer'] and self.timer_callbacks['pause_timer']:
                self.timer_callbacks['pause_timer']()
                
            elif actions['should_resume_timer'] and self.timer_callbacks['resume_timer']:
                self.timer_callbacks['resume_timer']()
                
            elif actions['should_start_timer'] and self.timer_callbacks['start_timer']:
                self.timer_callbacks['start_timer']()
                
        except Exception as e:
            print(f"Error executing timer control: {e}")
    
    def get_match_state(self) -> Dict:
        """Get current match state"""
        return self.match_state.copy()
    
    def reset_match_state(self):
        """Reset match state for new match"""
        self.match_state = {
            'is_fighting': False,
            'timer_running': True,
            'last_gesture': 'none',
            'last_gesture_time': 0,
            'referee_confidence': 0.0
        }
        self.gesture_history.clear()
        self.referee_detection_history.clear()


def main():
    """Test the referee match controller"""
    controller = RefereeMatchController()
    
    # Test with camera
    cap = cv2.VideoCapture(0)
    
    print("🤖 Referee Match Controller - Press 'q' to quit")
    print("Gestures detected:")
    print("- Combat Start: Both arms extended horizontally")
    print("- Combat Stop: Both hands raised up")
    print("- Submission Stop: Arms moving apart/down")
    print("- Belt Adjustment: Pointing down")
    print("- Timer Restart: Arms apart horizontally")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Analyze frame
        result = controller.analyze_frame(frame)
        
        # Display results
        if result['referee_detected']:
            cv2.putText(frame, "REFEREE DETECTED", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            if result['gesture_detected'] != 'none':
                cv2.putText(frame, f"GESTURE: {result['gesture_detected']}", 
                           (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(frame, f"CONFIDENCE: {result['gesture_confidence']:.2f}", 
                           (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            if result['timer_action'] != 'none':
                cv2.putText(frame, f"TIMER: {result['timer_action']}", 
                           (50, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.imshow('Referee Match Controller', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()