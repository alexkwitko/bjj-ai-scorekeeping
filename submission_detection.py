#!/usr/bin/env python3
"""
Enhanced Referee-Based Submission Detection System
Focuses on referee gestures to detect match control events and timer control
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

class RefereeBasedMatchController:
    """Referee gesture-based match control and submission detection"""
    
    def __init__(self, gesture_database_path="referee_gestures/data/gesture_database.json"):
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        
        # Initialize MediaPipe with higher confidence for referee detection
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,  # Focus on referee hands
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        
        # Load referee gesture database
        self.gesture_database = self._load_gesture_database(gesture_database_path)
        
        # Gesture detection history for temporal analysis
        self.gesture_history = deque(maxlen=90)  # 3 seconds at 30fps
        self.referee_detection_history = deque(maxlen=30)  # 1 second
        self.gesture_confidence_history = deque(maxlen=60)  # 2 seconds
        
        # Current match state
        self.match_state = {
            'is_fighting': False,
            'timer_running': True,
            'last_gesture': 'none',
            'last_gesture_time': 0,
            'referee_confidence': 0.0
        }
        
        # Callback functions for timer control
        self.timer_callbacks = {
            'start_timer': None,
            'stop_timer': None,
            'pause_timer': None,
            'resume_timer': None
        }
        
        # Critical referee gestures for match control
        self.critical_gestures = {
            'combat_start': {
                'action': 'start_fighting',
                'timer_action': 'resume_timer',
                'confidence_threshold': 0.75
            },
            'combat_stop': {
                'action': 'stop_fighting', 
                'timer_action': 'pause_timer',
                'confidence_threshold': 0.8
            },
            'submission_stop': {
                'action': 'match_end',
                'timer_action': 'stop_timer',
                'confidence_threshold': 0.85
            },
            'belt_adjustment': {
                'action': 'pause_for_adjustment',
                'timer_action': 'pause_timer',
                'confidence_threshold': 0.7
            },
            'timer_pause': {
                'action': 'medical_timeout',
                'timer_action': 'pause_timer', 
                'confidence_threshold': 0.8
            },
            'timer_restart': {
                'action': 'resume_fighting',
                'timer_action': 'resume_timer',
                'confidence_threshold': 0.75
            },
            'match_end': {
                'action': 'end_match',
                'timer_action': 'stop_timer',
                'confidence_threshold': 0.8
            }
        }
        
    def _load_gesture_database(self, database_path: str) -> Dict:
        """Load referee gesture database"""
        try:
            if os.path.exists(database_path):
                with open(database_path, 'r') as f:
                    return json.load(f)
            else:
                print(f"Warning: Gesture database not found at {database_path}")
                return self._create_default_gesture_patterns()
        except Exception as e:
            print(f"Error loading gesture database: {e}")
            return self._create_default_gesture_patterns()
    
    def _create_default_gesture_patterns(self) -> Dict:
        """Create default gesture patterns based on common referee signals"""
        return {
            'combat_start': {
                'description': 'Both arms extended forward/apart to start combat',
                'key_features': {
                    'both_arms_extended': True,
                    'arm_separation': 0.3,
                    'hand_height_level': True
                }
            },
            'combat_stop': {
                'description': 'Both hands raised up in stop gesture',
                'key_features': {
                    'both_hands_raised': True,
                    'hands_above_shoulders': True,
                    'palms_forward': True
                }
            },
            'submission_stop': {
                'description': 'Quick separation gesture or downward motion',
                'key_features': {
                    'rapid_arm_movement': True,
                    'separation_gesture': True,
                    'urgent_movement': True
                }
            },
            'belt_adjustment': {
                'description': 'Pointing downward or adjustment gesture',
                'key_features': {
                    'pointing_down': True,
                    'single_arm_gesture': True
                }
            }
        }
    
    def set_timer_callbacks(self, callbacks: Dict[str, Callable]):
        """Set callback functions for timer control"""
        for callback_name, callback_func in callbacks.items():
            if callback_name in self.timer_callbacks:
                self.timer_callbacks[callback_name] = callback_func
    
    def analyze_referee_gestures(self, frame: np.ndarray) -> Dict:
        """
        Main function to analyze referee gestures and control match/timer
        """
        try:
            current_time = time.time()
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Get pose and hand detection results
            pose_results = self.pose.process(rgb_frame)
            hand_results = self.hands.process(rgb_frame)
            
            # Initialize analysis result
            analysis_result = {
                'referee_detected': False,
                'gesture_detected': 'none',
                'gesture_confidence': 0.0,
                'match_action': 'none',
                'timer_action': 'none',
                'should_stop_timer': False,
                'should_start_timer': False,
                'should_pause_timer': False,
                'should_resume_timer': False,
                'details': {}
            }
            
            # 1. Detect referee in frame
            referee_detection = self._detect_referee_in_frame(pose_results, hand_results, frame)
            
            if not referee_detection['referee_detected']:
                return analysis_result
            
            analysis_result['referee_detected'] = True
            analysis_result['details']['referee_info'] = referee_detection
            
            # 2. Classify referee gesture
            gesture_classification = self._classify_referee_gesture(
                referee_detection['pose_landmarks'],
                referee_detection['hand_landmarks']
            )
            
            analysis_result.update({
                'gesture_detected': gesture_classification['gesture_type'],
                'gesture_confidence': gesture_classification['confidence'],
                'details': {**analysis_result['details'], 'gesture_details': gesture_classification}
            })
            
            # 3. Update gesture history for temporal consistency
            self.gesture_history.append({
                'timestamp': current_time,
                'gesture': gesture_classification['gesture_type'],
                'confidence': gesture_classification['confidence']
            })
            
            # 4. Determine if we should act on this gesture
            should_act = self._should_act_on_gesture(gesture_classification, current_time)
            
            if should_act:
                # 5. Execute match/timer control actions
                actions = self._execute_gesture_actions(gesture_classification)
                analysis_result.update(actions)
                
                # Update match state
                self._update_match_state(gesture_classification['gesture_type'], current_time)
            
            return analysis_result
            
        except Exception as e:
            print(f"Error in referee gesture analysis: {e}")
            return {
                'referee_detected': False,
                'gesture_detected': 'error',
                'error': str(e)
            }
    
    def _detect_referee_in_frame(self, pose_results, hand_results, frame: np.ndarray) -> Dict:
        """Detect and identify the referee in the frame"""
        try:
            referee_info = {
                'referee_detected': False,
                'confidence': 0.0,
                'pose_landmarks': None,
                'hand_landmarks': None,
                'referee_indicators': []
            }
            
            if not pose_results.pose_landmarks:
                return referee_info
            
            # Extract pose landmarks
            landmarks = pose_results.pose_landmarks.landmark
            
            # Check if this person is likely the referee
            referee_indicators = []
            confidence = 0.0
            
            # 1. Standing position (referees are usually standing)
            standing_score = self._check_standing_position(landmarks)
            if standing_score > 0.7:
                referee_indicators.append('standing_position')
                confidence += 0.25
            
            # 2. Central position in frame (referees often in center)
            center_score = self._check_central_position(landmarks)
            if center_score > 0.6:
                referee_indicators.append('central_position') 
                confidence += 0.15
            
            # 3. Uniform color analysis (referees wear different colors)
            uniform_score = self._check_referee_uniform(frame, landmarks)
            if uniform_score > 0.6:
                referee_indicators.append('referee_uniform')
                confidence += 0.2
            
            # 4. Authoritative posture (arms extended, gesturing)
            authority_score = self._check_authority_posture(landmarks)
            if authority_score > 0.5:
                referee_indicators.append('authority_posture')
                confidence += 0.3
            
            # 5. Distance from ground action (referees maintain distance)
            distance_score = self._check_distance_from_action(landmarks, frame)
            if distance_score > 0.5:
                referee_indicators.append('appropriate_distance')
                confidence += 0.1
            
            if confidence > 0.6:  # Threshold for referee detection
                referee_info.update({
                    'referee_detected': True,
                    'confidence': min(confidence, 1.0),
                    'pose_landmarks': self._extract_pose_landmarks(pose_results),
                    'hand_landmarks': self._extract_hand_landmarks(hand_results),
                    'referee_indicators': referee_indicators
                })
                
                # Update referee detection history
                self.referee_detection_history.append(confidence)
            
            return referee_info
            
        except Exception as e:
            return {
                'referee_detected': False,
                'error': str(e)
            }
    
    def _detect_tapping(self, hand_results, pose_results) -> Dict:
        """Detect tapping out motions"""
        try:
            tap_indicators = {
                'detected': False,
                'tap_count': 0,
                'tap_intensity': 0.0,
                'tap_location': 'unknown',
                'confidence': 0.0
            }
            
            if not hand_results.multi_hand_landmarks:
                return tap_indicators
                
            current_taps = 0
            
            for hand_landmarks in hand_results.multi_hand_landmarks:
                # Analyze hand motion for rapid tapping
                wrist = hand_landmarks.landmark[0]  # Wrist landmark
                fingertips = [
                    hand_landmarks.landmark[4],   # Thumb
                    hand_landmarks.landmark[8],   # Index
                    hand_landmarks.landmark[12],  # Middle
                    hand_landmarks.landmark[16],  # Ring
                    hand_landmarks.landmark[20]   # Pinky
                ]
                
                # Check for rapid vertical motion (tapping)
                tap_motion = self._analyze_tap_motion(wrist, fingertips)
                if tap_motion['is_tapping']:
                    current_taps += 1
                    tap_indicators['tap_intensity'] = max(
                        tap_indicators['tap_intensity'], 
                        tap_motion['intensity']
                    )
                    
            # Update tap history
            self.tap_history.append(current_taps)
            
            # Count taps in recent history
            recent_taps = sum(self.tap_history)
            
            # Determine if significant tapping detected
            if recent_taps >= 6:  # 6 taps in 1 second = likely submission
                tap_indicators.update({
                    'detected': True,
                    'tap_count': recent_taps,
                    'confidence': min(recent_taps / 10.0, 1.0),
                    'tap_location': self._determine_tap_location(pose_results)
                })
                
            return tap_indicators
            
        except Exception as e:
            print(f"Error detecting tapping: {e}")
            return {'detected': False, 'error': str(e)}
    
    def _analyze_tap_motion(self, wrist, fingertips) -> Dict:
        """Analyze hand motion for tapping patterns"""
        try:
            # Calculate motion intensity
            if not hasattr(self, '_previous_wrist_pos'):
                self._previous_wrist_pos = (wrist.x, wrist.y)
                return {'is_tapping': False, 'intensity': 0.0}
                
            # Calculate motion delta
            prev_x, prev_y = self._previous_wrist_pos
            curr_x, curr_y = wrist.x, wrist.y
            
            motion_delta = ((curr_x - prev_x)**2 + (curr_y - prev_y)**2)**0.5
            
            # Update previous position
            self._previous_wrist_pos = (curr_x, curr_y)
            
            # Check for rapid motion indicating tapping
            is_tapping = motion_delta > 0.02  # Threshold for tap motion
            intensity = min(motion_delta * 10, 1.0)
            
            return {
                'is_tapping': is_tapping,
                'intensity': intensity,
                'motion_delta': motion_delta
            }
            
        except Exception as e:
            return {'is_tapping': False, 'intensity': 0.0, 'error': str(e)}
    
    def _determine_tap_location(self, pose_results) -> str:
        """Determine where the tapping is occurring"""
        try:
            if not pose_results.pose_landmarks:
                return 'unknown'
                
            # Analyze body position to determine tap location
            landmarks = pose_results.pose_landmarks.landmark
            
            # Check if person is on back (legs up = guard/mount)
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
            left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
            
            if left_knee.y < left_hip.y:  # Knees above hips
                return 'ground_guard'
            else:
                return 'standing_ground'
                
        except Exception as e:
            return 'unknown'
    
    def _detect_facial_distress(self, face_results) -> Dict:
        """Detect facial expressions indicating distress/choking"""
        try:
            distress_indicators = {
                'detected': False,
                'distress_level': 0.0,
                'indicators': [],
                'confidence': 0.0
            }
            
            if not face_results.multi_face_landmarks:
                return distress_indicators
                
            for face_landmarks in face_results.multi_face_landmarks:
                # Analyze key facial features
                distress_score = 0.0
                indicators = []
                
                # Check mouth opening (gasping)
                mouth_analysis = self._analyze_mouth_opening(face_landmarks)
                if mouth_analysis['wide_open']:
                    distress_score += 0.3
                    indicators.append('mouth_open')
                    
                # Check eye strain/squinting
                eye_analysis = self._analyze_eye_strain(face_landmarks)
                if eye_analysis['strain_detected']:
                    distress_score += 0.2
                    indicators.append('eye_strain')
                    
                # Check facial asymmetry (pain response)
                asymmetry = self._check_facial_asymmetry(face_landmarks)
                if asymmetry > 0.1:
                    distress_score += 0.2
                    indicators.append('facial_asymmetry')
                
                # Check forehead tension
                forehead_tension = self._analyze_forehead_tension(face_landmarks)
                if forehead_tension > 0.15:
                    distress_score += 0.1
                    indicators.append('forehead_tension')
                
                if distress_score > 0.4:  # Threshold for distress
                    distress_indicators.update({
                        'detected': True,
                        'distress_level': distress_score,
                        'indicators': indicators,
                        'confidence': min(distress_score, 1.0)
                    })
                    
            return distress_indicators
            
        except Exception as e:
            print(f"Error detecting facial distress: {e}")
            return {'detected': False, 'error': str(e)}
    
    def _analyze_mouth_opening(self, face_landmarks) -> Dict:
        """Analyze mouth opening for gasping/distress"""
        try:
            # Key mouth landmarks
            upper_lip = face_landmarks.landmark[13]
            lower_lip = face_landmarks.landmark[14]
            left_mouth = face_landmarks.landmark[61]
            right_mouth = face_landmarks.landmark[291]
            
            # Calculate mouth opening
            vertical_opening = abs(upper_lip.y - lower_lip.y)
            horizontal_opening = abs(left_mouth.x - right_mouth.x)
            
            # Determine if mouth is wide open (gasping)
            wide_open = vertical_opening > 0.02 and horizontal_opening > 0.03
            
            return {
                'wide_open': wide_open,
                'vertical_opening': vertical_opening,
                'horizontal_opening': horizontal_opening,
                'opening_ratio': vertical_opening / (horizontal_opening + 1e-6)
            }
            
        except Exception as e:
            return {'wide_open': False, 'error': str(e)}
    
    def _analyze_eye_strain(self, face_landmarks) -> Dict:
        """Analyze eye area for strain/squinting"""
        try:
            # Eye landmarks (simplified)
            left_eye_top = face_landmarks.landmark[159]
            left_eye_bottom = face_landmarks.landmark[145]
            right_eye_top = face_landmarks.landmark[386]
            right_eye_bottom = face_landmarks.landmark[374]
            
            # Calculate eye opening
            left_opening = abs(left_eye_top.y - left_eye_bottom.y)
            right_opening = abs(right_eye_top.y - right_eye_bottom.y)
            
            # Check for squinting (very small opening)
            squinting = left_opening < 0.005 or right_opening < 0.005
            
            return {
                'strain_detected': squinting,
                'left_opening': left_opening,
                'right_opening': right_opening,
                'asymmetry': abs(left_opening - right_opening)
            }
            
        except Exception as e:
            return {'strain_detected': False, 'error': str(e)}
    
    def _check_facial_asymmetry(self, face_landmarks) -> float:
        """Check for facial asymmetry indicating pain/strain"""
        try:
            # Get center line
            nose_tip = face_landmarks.landmark[1]
            chin = face_landmarks.landmark[18]
            
            # Get left and right features
            left_cheek = face_landmarks.landmark[116]
            right_cheek = face_landmarks.landmark[345]
            left_eye = face_landmarks.landmark[33]
            right_eye = face_landmarks.landmark[263]
            
            # Calculate asymmetry
            cheek_asymmetry = abs((left_cheek.x - nose_tip.x) - (nose_tip.x - right_cheek.x))
            eye_asymmetry = abs((left_eye.x - nose_tip.x) - (nose_tip.x - right_eye.x))
            
            total_asymmetry = (cheek_asymmetry + eye_asymmetry) / 2
            return total_asymmetry
            
        except Exception as e:
            return 0.0
    
    def _analyze_forehead_tension(self, face_landmarks) -> float:
        """Analyze forehead for tension/wrinkle patterns"""
        try:
            # Forehead landmarks
            forehead_center = face_landmarks.landmark[9]
            forehead_left = face_landmarks.landmark[109]
            forehead_right = face_landmarks.landmark[338]
            
            # Calculate tension based on landmark positioning
            # (This is simplified - real tension detection would need more landmarks)
            tension_score = abs(forehead_left.y - forehead_right.y) * 2
            
            return tension_score
            
        except Exception as e:
            return 0.0
    
    def _analyze_submission_positions(self, pose_results) -> Dict:
        """Analyze body positions for submission attempts"""
        try:
            analysis = {
                'submission_likely': False,
                'type': 'none',
                'confidence': 0.0,
                'details': {}
            }
            
            if not pose_results.pose_landmarks:
                return analysis
                
            landmarks = pose_results.pose_landmarks.landmark
            
            # Analyze for different submission positions
            submission_scores = {}
            
            # Check for choke positions
            choke_score = self._check_choke_position(landmarks)
            submission_scores['choke'] = choke_score
            
            # Check for armbar positions  
            armbar_score = self._check_armbar_position(landmarks)
            submission_scores['armbar'] = armbar_score
            
            # Check for triangle positions
            triangle_score = self._check_triangle_position(landmarks)
            submission_scores['triangle'] = triangle_score
            
            # Determine most likely submission
            max_score = max(submission_scores.values())
            if max_score > 0.6:
                submission_type = max(submission_scores, key=submission_scores.get)
                analysis.update({
                    'submission_likely': True,
                    'type': submission_type,
                    'confidence': max_score,
                    'details': {
                        'scores': submission_scores,
                        'position_analysis': self._get_position_details(landmarks)
                    }
                })
                
            return analysis
            
        except Exception as e:
            return {
                'submission_likely': False,
                'type': 'none',
                'confidence': 0.0,
                'details': {'error': str(e)}
            }
    
    def _check_choke_position(self, landmarks) -> float:
        """Check for choke submission positions"""
        try:
            score = 0.0
            
            # Get key landmarks
            neck = landmarks[self.mp_pose.PoseLandmark.NOSE]
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            
            # Check if hands are near neck area
            left_neck_distance = ((left_wrist.x - neck.x)**2 + (left_wrist.y - neck.y)**2)**0.5
            right_neck_distance = ((right_wrist.x - neck.x)**2 + (right_wrist.y - neck.y)**2)**0.5
            
            # Score based on hand proximity to neck
            if left_neck_distance < 0.1:
                score += 0.4
            if right_neck_distance < 0.1:
                score += 0.4
                
            # Check for arm positioning around neck
            if left_wrist.y < neck.y and right_wrist.y < neck.y:  # Both hands above neck
                score += 0.2
                
            return min(score, 1.0)
            
        except Exception as e:
            return 0.0
    
    def _check_armbar_position(self, landmarks) -> float:
        """Check for armbar submission positions"""
        try:
            score = 0.0
            
            # Get arm landmarks
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            left_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW]
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            right_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            
            # Check for arm hyperextension
            left_arm_angle = self._calculate_joint_angle(left_shoulder, left_elbow, left_wrist)
            right_arm_angle = self._calculate_joint_angle(right_shoulder, right_elbow, right_wrist)
            
            # Armbar typically shows hyperextended arm (angle > 160 degrees)
            if left_arm_angle > 160 or left_arm_angle < 20:  # Very straight or hyperextended
                score += 0.5
            if right_arm_angle > 160 or right_arm_angle < 20:
                score += 0.5
                
            return min(score, 1.0)
            
        except Exception as e:
            return 0.0
    
    def _check_triangle_position(self, landmarks) -> float:
        """Check for triangle choke positions"""
        try:
            score = 0.0
            
            # Get leg landmarks
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
            left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
            right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]
            
            # Get head/neck area
            neck = landmarks[self.mp_pose.PoseLandmark.NOSE]
            
            # Check if legs are in triangle position (knees up, near head)
            left_knee_height = left_hip.y - left_knee.y
            right_knee_height = right_hip.y - right_knee.y
            
            # Triangle requires legs to be elevated
            if left_knee_height > 0.1 or right_knee_height > 0.1:
                score += 0.3
                
            # Check knee proximity to head (triangle lock)
            left_knee_neck_dist = ((left_knee.x - neck.x)**2 + (left_knee.y - neck.y)**2)**0.5
            right_knee_neck_dist = ((right_knee.x - neck.x)**2 + (right_knee.y - neck.y)**2)**0.5
            
            if left_knee_neck_dist < 0.15 or right_knee_neck_dist < 0.15:
                score += 0.4
                
            return min(score, 1.0)
            
        except Exception as e:
            return 0.0
    
    def _calculate_joint_angle(self, point1, point2, point3) -> float:
        """Calculate angle at point2 between point1-point2-point3"""
        try:
            # Vector from point2 to point1
            v1 = (point1.x - point2.x, point1.y - point2.y)
            # Vector from point2 to point3  
            v2 = (point3.x - point2.x, point3.y - point2.y)
            
            # Calculate dot product
            dot_product = v1[0] * v2[0] + v1[1] * v2[1]
            
            # Calculate magnitudes
            mag1 = (v1[0]**2 + v1[1]**2)**0.5
            mag2 = (v2[0]**2 + v2[1]**2)**0.5
            
            if mag1 == 0 or mag2 == 0:
                return 0
                
            # Calculate cosine and angle
            cos_angle = dot_product / (mag1 * mag2)
            cos_angle = max(-1, min(1, cos_angle))  # Clamp to valid range
            angle_rad = math.acos(cos_angle)
            angle_deg = math.degrees(angle_rad)
            
            return angle_deg
            
        except Exception as e:
            return 0.0
    
    def _get_position_details(self, landmarks) -> Dict:
        """Get detailed position analysis"""
        try:
            return {
                'body_orientation': self._get_body_orientation(landmarks),
                'limb_positions': self._get_limb_positions(landmarks),
                'center_of_mass': self._get_center_of_mass(landmarks)
            }
        except:
            return {}
    
    def _get_body_orientation(self, landmarks) -> str:
        """Determine body orientation (standing, ground, side, back)"""
        try:
            hip_y = (landmarks[self.mp_pose.PoseLandmark.LEFT_HIP].y + 
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP].y) / 2
            shoulder_y = (landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER].y + 
                         landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER].y) / 2
            
            if shoulder_y < hip_y - 0.1:
                return 'inverted'
            elif hip_y < shoulder_y - 0.2:
                return 'standing'
            else:
                return 'ground'
                
        except:
            return 'unknown'
    
    def _get_limb_positions(self, landmarks) -> Dict:
        """Get positions of all limbs"""
        try:
            return {
                'left_arm_angle': self._calculate_joint_angle(
                    landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER],
                    landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW], 
                    landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
                ),
                'right_arm_angle': self._calculate_joint_angle(
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER],
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW],
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST] 
                ),
                'left_leg_angle': self._calculate_joint_angle(
                    landmarks[self.mp_pose.PoseLandmark.LEFT_HIP],
                    landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE],
                    landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE]
                ),
                'right_leg_angle': self._calculate_joint_angle(
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP],
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE],
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE]
                )
            }
        except:
            return {}
    
    def _get_center_of_mass(self, landmarks) -> Tuple[float, float]:
        """Calculate approximate center of mass"""
        try:
            key_points = [
                landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER],
                landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER],
                landmarks[self.mp_pose.PoseLandmark.LEFT_HIP],
                landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
            ]
            
            avg_x = sum(p.x for p in key_points) / len(key_points)
            avg_y = sum(p.y for p in key_points) / len(key_points)
            
            return (avg_x, avg_y)
            
        except:
            return (0.5, 0.5)
    
    def _detect_referee_intervention(self, pose_results) -> Dict:
        """Detect when referee intervention is needed"""
        try:
            intervention = {
                'intervention_needed': False,
                'urgency': 'low',
                'reason': 'none',
                'confidence': 0.0
            }
            
            if not pose_results.pose_landmarks:
                return intervention
                
            # Check for referee stopping motion (arms crossed, hands up)
            landmarks = pose_results.pose_landmarks.landmark
            
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            
            # Check for stop gesture (both hands raised)
            both_hands_up = (left_wrist.y < left_shoulder.y and 
                           right_wrist.y < right_shoulder.y)
                           
            if both_hands_up:
                intervention.update({
                    'intervention_needed': True,
                    'urgency': 'high',
                    'reason': 'referee_stop_signal',
                    'confidence': 0.8
                })
                
            return intervention
            
        except Exception as e:
            return {
                'intervention_needed': False,
                'urgency': 'low', 
                'reason': 'error',
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _calculate_urgency(self, submission_analysis) -> str:
        """Calculate overall urgency level"""
        try:
            urgency_score = 0.0
            
            if submission_analysis['tap_detected']:
                urgency_score += 1.0  # Maximum urgency for tapping
                
            if submission_analysis['submission_attempt']:
                urgency_score += submission_analysis['confidence'] * 0.6
                
            if submission_analysis['referee_action_needed']:
                urgency_score += 0.8
                
            # Check facial distress
            if 'facial_distress' in submission_analysis['details']:
                if submission_analysis['details']['facial_distress']['detected']:
                    urgency_score += 0.4
                    
            # Determine urgency level
            if urgency_score >= 1.0:
                return 'critical'
            elif urgency_score >= 0.7:
                return 'high'
            elif urgency_score >= 0.4:
                return 'medium'
            else:
                return 'low'
                
        except Exception as e:
            return 'low'


def main():
    """Test submission detection system"""
    detector = SubmissionDetector()
    
    # Test with camera
    cap = cv2.VideoCapture(0)
    
    print("Submission Detection System - Press 'q' to quit")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Detect submissions
        result = detector.detect_submissions(frame)
        
        # Display results
        if result['tap_detected']:
            cv2.putText(frame, "TAP DETECTED!", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                       
        if result['submission_attempt']:
            cv2.putText(frame, f"SUBMISSION: {result['submission_type']}", 
                       (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                       
        if result['referee_action_needed']:
            cv2.putText(frame, "REFEREE ACTION NEEDED", (50, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                       
        # Show urgency level
        color = {
            'critical': (0, 0, 255),
            'high': (0, 128, 255), 
            'medium': (0, 255, 255),
            'low': (0, 255, 0)
        }.get(result['urgency'], (128, 128, 128))
        
        cv2.putText(frame, f"URGENCY: {result['urgency'].upper()}", 
                   (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        cv2.imshow('Submission Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()