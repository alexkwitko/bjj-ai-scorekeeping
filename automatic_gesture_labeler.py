"""
Automatic Gesture Labeling System
Analyzes video content and automatically labels gestures based on patterns
"""

import cv2
import numpy as np
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
import mediapipe as mp
from control_gesture_classifier import ControlGesture
from pose_utils import count_fingers, detect_referee_arm_with_bracelet

@dataclass
class AutoLabel:
    clip_id: str
    start_time: float
    end_time: float
    gesture_type: str
    confidence: float
    method: str  # "pattern", "sequence", "context", "heuristic"
    evidence: Dict[str, Any]
    needs_verification: bool = False

class AutomaticGestureLabeler:
    """
    Automatically analyzes video content and labels gestures based on:
    - Visual patterns (finger counting, arm positions)
    - Temporal sequences (scoring patterns)
    - Context clues (match events, referee positioning)
    - Heuristic rules (BJJ competition knowledge)
    """
    
    def __init__(self, data_dir: str = "auto_labeling_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Pattern recognition rules
        self.scoring_patterns = {
            "takedown": {"fingers": 2, "context": ["ground_transition", "standing_to_ground"]},
            "sweep": {"fingers": 2, "context": ["guard_reversal", "position_change"]},
            "guard_pass": {"fingers": 3, "context": ["side_control", "mount_attempt"]},
            "mount": {"fingers": 4, "context": ["top_position", "dominant_control"]},
            "back_control": {"fingers": 4, "context": ["hooks_in", "rear_control"]},
            "knee_on_belly": {"fingers": 2, "context": ["knee_pressure", "transitional"]},
            "advantage": {"fingers": 1, "context": ["near_score", "positional_attempt"]}
        }
        
        self.control_patterns = {
            "match_start": {"visual": ["referee_center", "fighters_ready"], "audio": ["combate"]},
            "match_stop": {"visual": ["referee_intervention", "arms_up"], "audio": ["parou"]},
            "advantage_call": {"visual": ["referee_point", "arm_extended"], "context": ["near_score"]},
            "penalty": {"visual": ["referee_stern", "finger_point"], "context": ["rule_violation"]},
            "submission_attempt": {"visual": ["fighter_tap", "referee_watch"], "context": ["joint_lock", "choke"]},
            "out_of_bounds": {"visual": ["mat_edge", "referee_move"], "context": ["boundary_reset"]},
            "winner_declaration": {"visual": ["arm_raised", "victory_gesture"], "context": ["match_end"]}
        }
    
    def auto_label_video(self, video_path: str, clip_data: List[Dict]) -> List[AutoLabel]:
        """
        Automatically label all clips from a video
        
        Args:
            video_path: Path to the source video
            clip_data: List of clip information (start_time, end_time, clip_path, etc.)
            
        Returns:
            List of automatic labels
        """
        
        self.logger.info(f"🤖 Starting automatic labeling for: {video_path}")
        
        labels = []
        
        for i, clip_info in enumerate(clip_data):
            try:
                clip_labels = self.analyze_clip(clip_info)
                labels.extend(clip_labels)
                
                if i % 10 == 0:
                    self.logger.info(f"Processed {i}/{len(clip_data)} clips")
                    
            except Exception as e:
                self.logger.error(f"Error processing clip {clip_info.get('clip_id', i)}: {e}")
                continue
        
        self.logger.info(f"✅ Auto-labeling complete: {len(labels)} labels generated")
        
        return labels
    
    def analyze_clip(self, clip_info: Dict) -> List[AutoLabel]:
        """Analyze a single clip and generate automatic labels"""
        
        clip_path = clip_info.get('clip_path')
        clip_id = clip_info.get('clip_id', 'unknown')
        start_time = clip_info.get('start_time', 0)
        end_time = clip_info.get('end_time', 10)
        
        if not clip_path or not Path(clip_path).exists():
            return []
        
        labels = []
        
        try:
            cap = cv2.VideoCapture(clip_path)
            if not cap.isOpened():
                return labels
            
            # Analyze key frames
            frame_analysis = self._analyze_key_frames(cap, clip_id)
            
            # Pattern-based labeling
            pattern_labels = self._detect_scoring_patterns(frame_analysis, clip_id, start_time, end_time)
            labels.extend(pattern_labels)
            
            # Sequence-based labeling
            sequence_labels = self._detect_action_sequences(frame_analysis, clip_id, start_time, end_time)
            labels.extend(sequence_labels)
            
            # Context-based labeling
            context_labels = self._detect_context_clues(frame_analysis, clip_id, start_time, end_time)
            labels.extend(context_labels)
            
            cap.release()
            
        except Exception as e:
            self.logger.error(f"Error analyzing clip {clip_id}: {e}")
        
        return labels
    
    def _analyze_key_frames(self, cap: cv2.VideoCapture, clip_id: str) -> Dict[str, Any]:
        """Analyze key frames for visual patterns"""
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Sample frames throughout the clip
        frame_samples = [
            int(total_frames * 0.1),   # 10%
            int(total_frames * 0.3),   # 30%
            int(total_frames * 0.5),   # 50% (middle)
            int(total_frames * 0.7),   # 70%
            int(total_frames * 0.9)    # 90%
        ]
        
        analysis = {
            'finger_counts': [],
            'referee_arms': [],
            'hand_positions': [],
            'body_positions': [],
            'movement_patterns': [],
            'referee_presence': [],
            'fighter_positions': []
        }
        
        for frame_num in frame_samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            # Finger counting analysis
            finger_count = count_fingers(frame)
            analysis['finger_counts'].append(finger_count)
            
            # Referee arm detection
            referee_arm = detect_referee_arm_with_bracelet(frame)
            analysis['referee_arms'].append(referee_arm)
            
            # MediaPipe hand analysis
            hand_data = self._analyze_hands(frame)
            analysis['hand_positions'].append(hand_data)
            
            # MediaPipe pose analysis
            pose_data = self._analyze_poses(frame)
            analysis['body_positions'].append(pose_data)
            
            # Referee presence detection
            referee_present = self._detect_referee_presence(frame)
            analysis['referee_presence'].append(referee_present)
        
        return analysis
    
    def _analyze_hands(self, frame: np.ndarray) -> Dict[str, Any]:
        """Analyze hand positions and gestures"""
        
        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        hand_data = {
            'num_hands': 0,
            'hand_landmarks': [],
            'hand_positions': [],
            'gesture_confidence': 0.0
        }
        
        if results.multi_hand_landmarks:
            hand_data['num_hands'] = len(results.multi_hand_landmarks)
            
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract key landmarks
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    landmarks.append([landmark.x, landmark.y, landmark.z])
                
                hand_data['hand_landmarks'].append(landmarks)
                
                # Calculate hand position (center of palm)
                palm_center = np.mean(landmarks[:5], axis=0)  # Use first 5 landmarks
                hand_data['hand_positions'].append(palm_center.tolist())
        
        return hand_data
    
    def _analyze_poses(self, frame: np.ndarray) -> Dict[str, Any]:
        """Analyze body poses and positions"""
        
        results = self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        pose_data = {
            'pose_detected': False,
            'referee_position': None,
            'fighter_positions': [],
            'arm_positions': []
        }
        
        if results.pose_landmarks:
            pose_data['pose_detected'] = True
            
            # Extract key pose landmarks
            landmarks = []
            for landmark in results.pose_landmarks.landmark:
                landmarks.append([landmark.x, landmark.y, landmark.z, landmark.visibility])
            
            # Analyze arm positions (shoulders, elbows, wrists)
            if len(landmarks) > 16:  # Ensure we have arm landmarks
                left_shoulder = landmarks[11]
                right_shoulder = landmarks[12]
                left_elbow = landmarks[13]
                right_elbow = landmarks[14]
                left_wrist = landmarks[15]
                right_wrist = landmarks[16]
                
                pose_data['arm_positions'] = {
                    'left_arm': [left_shoulder, left_elbow, left_wrist],
                    'right_arm': [right_shoulder, right_elbow, right_wrist]
                }
        
        return pose_data
    
    def _detect_referee_presence(self, frame: np.ndarray) -> Dict[str, Any]:
        """Detect if referee is present and their general position"""
        
        # Simple heuristics for referee detection
        # This could be enhanced with a trained classifier
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        
        # Check for typical referee uniform colors (black/white stripes)
        # This is a simplified approach
        referee_data = {
            'present': False,
            'position': 'unknown',
            'confidence': 0.0
        }
        
        # Look for black and white patterns (referee shirt)
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Simple heuristic: if we find vertical line patterns, might be referee
        vertical_lines = 0
        for contour in contours:
            rect = cv2.boundingRect(contour)
            if rect[3] > rect[2] * 2:  # Height > 2 * width (vertical)
                vertical_lines += 1
        
        if vertical_lines > 5:  # Arbitrary threshold
            referee_data['present'] = True
            referee_data['confidence'] = min(0.8, vertical_lines / 10)
        
        return referee_data
    
    def _detect_scoring_patterns(self, frame_analysis: Dict, clip_id: str, 
                                start_time: float, end_time: float) -> List[AutoLabel]:
        """Detect scoring-related gesture patterns"""
        
        labels = []
        
        # Analyze finger count patterns
        finger_counts = [fc for fc in frame_analysis['finger_counts'] if fc > 0]
        referee_arms = [ra for ra in frame_analysis['referee_arms'] if ra]
        
        if finger_counts and referee_arms:
            # Most common finger count in the clip
            most_common_fingers = max(set(finger_counts), key=finger_counts.count)
            most_common_arm = max(set(referee_arms), key=referee_arms.count)
            
            # Determine gesture type based on finger count
            gesture_mapping = {
                1: "advantage",
                2: "two_points",  # takedown, sweep, knee_on_belly
                3: "three_points", # guard_pass
                4: "four_points"   # mount, back_control
            }
            
            if most_common_fingers in gesture_mapping:
                gesture_type = gesture_mapping[most_common_fingers]
                
                # Calculate confidence based on consistency
                consistency = finger_counts.count(most_common_fingers) / len(finger_counts)
                confidence = consistency * 0.8  # Max 80% for auto-labeling
                
                if confidence > 0.5:  # Minimum threshold
                    label = AutoLabel(
                        clip_id=clip_id,
                        start_time=start_time,
                        end_time=end_time,
                        gesture_type=gesture_type,
                        confidence=confidence,
                        method="pattern",
                        evidence={
                            "finger_count": most_common_fingers,
                            "referee_arm": most_common_arm,
                            "consistency": consistency,
                            "samples": len(finger_counts)
                        },
                        needs_verification=confidence < 0.7
                    )
                    labels.append(label)
        
        return labels
    
    def _detect_action_sequences(self, frame_analysis: Dict, clip_id: str,
                                start_time: float, end_time: float) -> List[AutoLabel]:
        """Detect action sequences and transitions"""
        
        labels = []
        
        # Analyze hand movement patterns
        hand_positions = frame_analysis['hand_positions']
        
        if len(hand_positions) >= 3:
            # Check for referee signaling patterns
            movement_detected = False
            
            for i in range(len(hand_positions) - 1):
                pos_data = hand_positions[i]
                if pos_data['num_hands'] > 0:
                    movement_detected = True
                    break
            
            if movement_detected:
                # This could be a referee signal
                label = AutoLabel(
                    clip_id=clip_id,
                    start_time=start_time,
                    end_time=end_time,
                    gesture_type="referee_signal",
                    confidence=0.6,
                    method="sequence",
                    evidence={
                        "movement_detected": True,
                        "hand_samples": len(hand_positions)
                    },
                    needs_verification=True  # Sequences need verification
                )
                labels.append(label)
        
        return labels
    
    def _detect_context_clues(self, frame_analysis: Dict, clip_id: str,
                             start_time: float, end_time: float) -> List[AutoLabel]:
        """Detect context-based patterns"""
        
        labels = []
        
        # Check referee presence consistency
        referee_presence = frame_analysis['referee_presence']
        referee_count = sum(1 for rp in referee_presence if rp['present'])
        
        if referee_count >= 3:  # Referee present in most frames
            # This is likely an active match moment
            avg_confidence = np.mean([rp['confidence'] for rp in referee_presence if rp['present']])
            
            if avg_confidence > 0.6:
                label = AutoLabel(
                    clip_id=clip_id,
                    start_time=start_time,
                    end_time=end_time,
                    gesture_type="active_match",
                    confidence=avg_confidence * 0.7,
                    method="context",
                    evidence={
                        "referee_presence_count": referee_count,
                        "avg_referee_confidence": avg_confidence
                    },
                    needs_verification=True
                )
                labels.append(label)
        
        return labels
    
    def save_auto_labels(self, labels: List[AutoLabel], video_id: str) -> str:
        """Save automatic labels to file"""
        
        output_path = self.data_dir / f"{video_id}_auto_labels.json"
        
        labels_data = {
            'video_id': video_id,
            'generation_time': datetime.now().isoformat(),
            'total_labels': len(labels),
            'labels': [
                {
                    'clip_id': label.clip_id,
                    'start_time': label.start_time,
                    'end_time': label.end_time,
                    'gesture_type': label.gesture_type,
                    'confidence': label.confidence,
                    'method': label.method,
                    'evidence': label.evidence,
                    'needs_verification': label.needs_verification
                }
                for label in labels
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(labels_data, f, indent=2)
        
        self.logger.info(f"💾 Auto-labels saved: {output_path}")
        
        return str(output_path)
    
    def get_labeling_statistics(self, labels: List[AutoLabel]) -> Dict[str, Any]:
        """Get statistics about automatic labeling"""
        
        if not labels:
            return {'total_labels': 0}
        
        gesture_types = {}
        methods = {}
        confidence_ranges = {'high': 0, 'medium': 0, 'low': 0}
        verification_needed = 0
        
        for label in labels:
            # Count gesture types
            gesture_types[label.gesture_type] = gesture_types.get(label.gesture_type, 0) + 1
            
            # Count methods
            methods[label.method] = methods.get(label.method, 0) + 1
            
            # Count confidence ranges
            if label.confidence >= 0.8:
                confidence_ranges['high'] += 1
            elif label.confidence >= 0.6:
                confidence_ranges['medium'] += 1
            else:
                confidence_ranges['low'] += 1
            
            # Count verification needed
            if label.needs_verification:
                verification_needed += 1
        
        return {
            'total_labels': len(labels),
            'gesture_types': gesture_types,
            'methods': methods,
            'confidence_ranges': confidence_ranges,
            'verification_needed': verification_needed,
            'verification_percentage': (verification_needed / len(labels)) * 100
        }

# Global instance
automatic_gesture_labeler = None

def initialize_automatic_gesture_labeler():
    """Initialize the automatic gesture labeler"""
    global automatic_gesture_labeler
    automatic_gesture_labeler = AutomaticGestureLabeler()
    return automatic_gesture_labeler

def get_automatic_gesture_labeler():
    """Get the global automatic gesture labeler"""
    global automatic_gesture_labeler
    if automatic_gesture_labeler is None:
        automatic_gesture_labeler = initialize_automatic_gesture_labeler()
    return automatic_gesture_labeler