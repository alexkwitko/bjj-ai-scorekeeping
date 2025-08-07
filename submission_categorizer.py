#!/usr/bin/env python3
"""
Submission Type Categorization System
Advanced categorization and classification of submission techniques
"""

import time
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, deque
import json
import logging
import cv2
import mediapipe as mp

class SubmissionFamily(Enum):
    CHOKES = "chokes"
    ARM_LOCKS = "arm_locks"
    LEG_LOCKS = "leg_locks"
    SHOULDER_LOCKS = "shoulder_locks"
    NECK_CRANKS = "neck_cranks"
    SPINAL_LOCKS = "spinal_locks"

class SubmissionDifficulty(Enum):
    BEGINNER = 1
    INTERMEDIATE = 2
    ADVANCED = 3
    EXPERT = 4
    MASTER = 5

class PositionFamily(Enum):
    GUARD = "guard"
    MOUNT = "mount"
    SIDE_CONTROL = "side_control"
    BACK_CONTROL = "back_control"
    KNEE_ON_BELLY = "knee_on_belly"
    TURTLE = "turtle"
    STANDING = "standing"
    TRANSITIONS = "transitions"

@dataclass
class SubmissionTechnique:
    name: str
    family: SubmissionFamily
    difficulty: SubmissionDifficulty
    common_positions: List[PositionFamily]
    body_parts_involved: List[str]
    typical_duration: Tuple[float, float]  # (min, max) seconds
    ibjjf_legal_belts: List[str]
    detection_patterns: Dict[str, Any]
    common_setups: List[str] = field(default_factory=list)
    common_counters: List[str] = field(default_factory=list)
    alternative_names: List[str] = field(default_factory=list)

@dataclass
class SubmissionAnalysis:
    technique: SubmissionTechnique
    confidence: float
    position_identified: Optional[PositionFamily]
    setup_phase_detected: bool
    finish_phase_detected: bool
    anatomical_correctness: float
    rule_compliance: bool
    typical_success_rate: float

class SubmissionCategorizer:
    """Advanced submission technique categorization and analysis"""
    
    def __init__(self):
        # Initialize MediaPipe components
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        
        # Initialize technique database
        self.techniques = self._initialize_technique_database()
        
        # Position detection
        self.position_analyzer = PositionAnalyzer()
        
        # Analysis history
        self.analysis_history = deque(maxlen=500)
        
        # Statistics
        self.categorization_stats = defaultdict(int)
        self.technique_frequency = defaultdict(int)
        
        self.logger = logging.getLogger(__name__)
    
    def _initialize_technique_database(self) -> Dict[str, SubmissionTechnique]:
        """Initialize comprehensive submission technique database"""
        techniques = {}
        
        # CHOKES
        techniques['rear_naked_choke'] = SubmissionTechnique(
            name="Rear Naked Choke",
            family=SubmissionFamily.CHOKES,
            difficulty=SubmissionDifficulty.BEGINNER,
            common_positions=[PositionFamily.BACK_CONTROL],
            body_parts_involved=['neck', 'arms'],
            typical_duration=(2.0, 8.0),
            ibjjf_legal_belts=['white', 'blue', 'purple', 'brown', 'black'],
            detection_patterns={
                'arm_behind_head': True,
                'forearm_pressure_on_neck': True,
                'body_hooks': True,
                'defensive_hand_positioning': True
            },
            common_setups=['back_take', 'turtle_attack', 'scramble'],
            common_counters=['hand_fighting', 'chin_tuck', 'turn_into_guard'],
            alternative_names=['RNC', 'Mata Leão', 'Sleeper Hold']
        )
        
        techniques['triangle_choke'] = SubmissionTechnique(
            name="Triangle Choke",
            family=SubmissionFamily.CHOKES,
            difficulty=SubmissionDifficulty.INTERMEDIATE,
            common_positions=[PositionFamily.GUARD, PositionFamily.MOUNT],
            body_parts_involved=['legs', 'neck', 'arm'],
            typical_duration=(3.0, 12.0),
            ibjjf_legal_belts=['white', 'blue', 'purple', 'brown', 'black'],
            detection_patterns={
                'leg_around_neck_and_arm': True,
                'figure_four_leg_position': True,
                'arm_trapped_across_body': True,
                'hip_pressure': True
            },
            common_setups=['armbar_transition', 'high_guard', 'failed_guard_pass'],
            common_counters=['posture_up', 'stack_pass', 'arm_extraction'],
            alternative_names=['Triângulo', 'Sankaku-jime']
        )
        
        techniques['guillotine'] = SubmissionTechnique(
            name="Guillotine Choke",
            family=SubmissionFamily.CHOKES,
            difficulty=SubmissionDifficulty.BEGINNER,
            common_positions=[PositionFamily.GUARD, PositionFamily.STANDING],
            body_parts_involved=['neck', 'arm'],
            typical_duration=(1.0, 6.0),
            ibjjf_legal_belts=['white', 'blue', 'purple', 'brown', 'black'],
            detection_patterns={
                'arm_under_chin': True,
                'head_control': True,
                'body_squeeze': True,
                'opponent_bent_forward': True
            },
            common_setups=['sprawl', 'failed_takedown', 'guard_pull'],
            common_counters=['head_pull_out', 'hip_pressure', 'guard_pass'],
            alternative_names=['Front Choke', 'Guillotina']
        )
        
        # ARM LOCKS
        techniques['armbar'] = SubmissionTechnique(
            name="Armbar",
            family=SubmissionFamily.ARM_LOCKS,
            difficulty=SubmissionDifficulty.BEGINNER,
            common_positions=[PositionFamily.GUARD, PositionFamily.MOUNT, PositionFamily.SIDE_CONTROL],
            body_parts_involved=['arm', 'elbow'],
            typical_duration=(1.5, 8.0),
            ibjjf_legal_belts=['white', 'blue', 'purple', 'brown', 'black'],
            detection_patterns={
                'arm_hyperextension': True,
                'legs_across_body': True,
                'hip_pressure_on_elbow': True,
                'arm_isolation': True
            },
            common_setups=['triangle_transition', 'mount_attack', 'guard_attack'],
            common_counters=['stack', 'roll_out', 'arm_bend'],
            alternative_names=['Juji-gatame', 'Straight Armlock', 'Chave de Braço']
        )
        
        techniques['kimura'] = SubmissionTechnique(
            name="Kimura",
            family=SubmissionFamily.ARM_LOCKS,
            difficulty=SubmissionDifficulty.INTERMEDIATE,
            common_positions=[PositionFamily.SIDE_CONTROL, PositionFamily.GUARD, PositionFamily.TURTLE],
            body_parts_involved=['shoulder', 'arm'],
            typical_duration=(2.0, 10.0),
            ibjjf_legal_belts=['white', 'blue', 'purple', 'brown', 'black'],
            detection_patterns={
                'figure_four_grip': True,
                'arm_behind_back': True,
                'shoulder_pressure': True,
                'rotational_force': True
            },
            common_setups=['side_control', 'closed_guard', 'turtle_top'],
            common_counters=['roll_with_pressure', 'grip_break', 'frame'],
            alternative_names=['Ude-garami', 'Reverse Armlock']
        )
        
        techniques['americana'] = SubmissionTechnique(
            name="Americana",
            family=SubmissionFamily.ARM_LOCKS,
            difficulty=SubmissionDifficulty.BEGINNER,
            common_positions=[PositionFamily.SIDE_CONTROL, PositionFamily.MOUNT],
            body_parts_involved=['shoulder', 'arm'],
            typical_duration=(2.0, 8.0),
            ibjjf_legal_belts=['white', 'blue', 'purple', 'brown', 'black'],
            detection_patterns={
                'figure_four_grip': True,
                'arm_pinned_to_mat': True,
                'shoulder_isolation': True,
                'upward_pressure': True
            },
            common_setups=['mount', 'side_control', 'knee_on_belly'],
            common_counters=['bridge', 'roll', 'frame_and_shrimp'],
            alternative_names=['Key Lock', 'Paint Brush']
        )
        
        # LEG LOCKS
        techniques['straight_ankle_lock'] = SubmissionTechnique(
            name="Straight Ankle Lock",
            family=SubmissionFamily.LEG_LOCKS,
            difficulty=SubmissionDifficulty.INTERMEDIATE,
            common_positions=[PositionFamily.GUARD],
            body_parts_involved=['ankle', 'achilles'],
            typical_duration=(1.0, 5.0),
            ibjjf_legal_belts=['blue', 'purple', 'brown', 'black'],
            detection_patterns={
                'leg_control': True,
                'ankle_pressure': True,
                'hip_positioning': True,
                'leg_extension': True
            },
            common_setups=['guard_pull', 'failed_pass', 'transition'],
            common_counters=['leg_extraction', 'counter_attack', 'roll'],
            alternative_names=['Achilles Lock', 'Straight Footlock']
        )
        
        techniques['heel_hook'] = SubmissionTechnique(
            name="Heel Hook",
            family=SubmissionFamily.LEG_LOCKS,
            difficulty=SubmissionDifficulty.EXPERT,
            common_positions=[PositionFamily.GUARD],
            body_parts_involved=['heel', 'knee'],
            typical_duration=(0.5, 3.0),
            ibjjf_legal_belts=['black'],  # Very restricted
            detection_patterns={
                'heel_control': True,
                'rotational_pressure': True,
                'leg_entanglement': True,
                'immediate_tap_response': True
            },
            common_setups=['leg_entanglement', 'transition', 'counter_attack'],
            common_counters=['immediate_tap', 'leg_positioning'],
            alternative_names=['Heel Twist', 'Ashi Garami']
        )
        
        # Add more techniques...
        return techniques
    
    def categorize_submission(self, submission_event, frame: np.ndarray = None, match_context: Dict[str, Any] = None) -> SubmissionAnalysis:
        """Categorize and analyze a submission technique"""
        try:
            # Extract basic information
            submission_category = submission_event.category.value
            additional_data = submission_event.additional_data
            
            # Identify specific technique
            technique = self._identify_specific_technique(submission_event, frame, additional_data)
            
            if not technique:
                # Default to generic technique
                technique = self._create_generic_technique(submission_category)
            
            # Analyze position
            position = self._analyze_position(frame, submission_event)
            
            # Analyze phases
            setup_detected = self._detect_setup_phase(submission_event, frame)
            finish_detected = self._detect_finish_phase(submission_event, frame)
            
            # Calculate anatomical correctness
            anatomical_score = self._analyze_anatomical_correctness(technique, submission_event, frame)
            
            # Check rule compliance
            rule_compliant = self._check_rule_compliance(technique, match_context)
            
            # Estimate success rate
            success_rate = self._estimate_success_rate(technique, submission_event, match_context)
            
            # Create analysis
            analysis = SubmissionAnalysis(
                technique=technique,
                confidence=submission_event.confidence,
                position_identified=position,
                setup_phase_detected=setup_detected,
                finish_phase_detected=finish_detected,
                anatomical_correctness=anatomical_score,
                rule_compliance=rule_compliant,
                typical_success_rate=success_rate
            )
            
            # Store analysis
            self.analysis_history.append(analysis)
            
            # Update statistics
            self.categorization_stats[technique.name] += 1
            self.technique_frequency[technique.family.value] += 1
            
            self.logger.info(f"Categorized submission: {technique.name} (confidence: {submission_event.confidence:.2f})")
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Error categorizing submission: {e}")
            
            # Return basic analysis
            generic_technique = self._create_generic_technique(submission_event.category.value)
            return SubmissionAnalysis(
                technique=generic_technique,
                confidence=0.5,
                position_identified=None,
                setup_phase_detected=False,
                finish_phase_detected=False,
                anatomical_correctness=0.5,
                rule_compliance=True,
                typical_success_rate=0.5
            )
    
    def _identify_specific_technique(self, submission_event, frame: np.ndarray, additional_data: Dict[str, Any]) -> Optional[SubmissionTechnique]:
        """Identify the specific submission technique"""
        category = submission_event.category.value
        
        # Check additional data for technique hints
        if 'choke_type' in additional_data:
            choke_type = additional_data['choke_type']
            if choke_type in self.techniques:
                return self.techniques[choke_type]
        
        if 'joint_lock_type' in additional_data:
            joint_type = additional_data['joint_lock_type']
            if joint_type in self.techniques:
                return self.techniques[joint_type]
        
        # Use pattern matching if frame is available
        if frame is not None:
            return self._pattern_match_technique(category, frame, submission_event)
        
        # Default to most common technique in category
        return self._get_most_common_technique(category)
    
    def _pattern_match_technique(self, category: str, frame: np.ndarray, submission_event) -> Optional[SubmissionTechnique]:
        """Match technique using visual pattern analysis"""
        try:
            # Convert frame to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Get pose landmarks
            pose = self.mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
            results = pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return None
            
            landmarks = results.pose_landmarks.landmark
            
            # Match patterns based on category
            if category == 'choke':
                return self._match_choke_pattern(landmarks)
            elif category in ['armbar', 'kimura', 'americana']:
                return self._match_arm_lock_pattern(landmarks, category)
            elif category == 'leg_lock':
                return self._match_leg_lock_pattern(landmarks)
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error in pattern matching: {e}")
            return None
    
    def _match_choke_pattern(self, landmarks) -> Optional[SubmissionTechnique]:
        """Match choke technique patterns"""
        try:
            # Get key landmarks
            left_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW]
            right_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW]
            nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
            left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
            right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]
            
            # Check for rear naked choke (arm behind head)
            left_arm_behind = left_elbow.x < nose.x and left_elbow.y < nose.y
            right_arm_behind = right_elbow.x > nose.x and right_elbow.y < nose.y
            
            if left_arm_behind or right_arm_behind:
                return self.techniques.get('rear_naked_choke')
            
            # Check for triangle (leg near head)
            left_leg_near_head = abs(left_knee.y - nose.y) < 0.3
            right_leg_near_head = abs(right_knee.y - nose.y) < 0.3
            
            if left_leg_near_head or right_leg_near_head:
                return self.techniques.get('triangle_choke')
            
            # Default to guillotine
            return self.techniques.get('guillotine')
            
        except Exception as e:
            self.logger.error(f"Error matching choke pattern: {e}")
            return None
    
    def _match_arm_lock_pattern(self, landmarks, category: str) -> Optional[SubmissionTechnique]:
        """Match arm lock technique patterns"""
        try:
            # Get arm landmarks
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            left_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW]
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            
            # Calculate arm extension
            arm_vector = np.array([left_wrist.x - left_elbow.x, left_wrist.y - left_elbow.y])
            shoulder_vector = np.array([left_elbow.x - left_shoulder.x, left_elbow.y - left_shoulder.y])
            
            # Calculate angle
            cos_angle = np.dot(arm_vector, shoulder_vector) / (np.linalg.norm(arm_vector) * np.linalg.norm(shoulder_vector))
            angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
            
            # Determine technique based on arm position
            if angle > 160:  # Straight arm
                return self.techniques.get('armbar')
            elif left_elbow.x < left_shoulder.x:  # Arm behind back
                return self.techniques.get('kimura')
            else:
                return self.techniques.get('americana')
            
        except Exception as e:
            self.logger.error(f"Error matching arm lock pattern: {e}")
            return None
    
    def _match_leg_lock_pattern(self, landmarks) -> Optional[SubmissionTechnique]:
        """Match leg lock technique patterns"""
        try:
            # Simple pattern matching for leg locks
            # This would require more sophisticated analysis in practice
            return self.techniques.get('straight_ankle_lock')
            
        except Exception as e:
            self.logger.error(f"Error matching leg lock pattern: {e}")
            return None
    
    def _get_most_common_technique(self, category: str) -> Optional[SubmissionTechnique]:
        """Get the most common technique for a category"""
        category_techniques = {
            'choke': 'rear_naked_choke',
            'armbar': 'armbar',
            'kimura': 'kimura',
            'leg_lock': 'straight_ankle_lock',
            'triangle': 'triangle_choke'
        }
        
        technique_name = category_techniques.get(category)
        return self.techniques.get(technique_name)
    
    def _create_generic_technique(self, category: str) -> SubmissionTechnique:
        """Create a generic technique for unknown submissions"""
        return SubmissionTechnique(
            name=f"Generic {category.title()}",
            family=SubmissionFamily.CHOKES if 'choke' in category else SubmissionFamily.ARM_LOCKS,
            difficulty=SubmissionDifficulty.INTERMEDIATE,
            common_positions=[PositionFamily.GUARD],
            body_parts_involved=['unknown'],
            typical_duration=(1.0, 10.0),
            ibjjf_legal_belts=['white', 'blue', 'purple', 'brown', 'black'],
            detection_patterns={}
        )
    
    def _analyze_position(self, frame: np.ndarray, submission_event) -> Optional[PositionFamily]:
        """Analyze the grappling position"""
        if frame is not None:
            return self.position_analyzer.analyze_position(frame)
        return None
    
    def _detect_setup_phase(self, submission_event, frame: np.ndarray) -> bool:
        """Detect if submission is in setup phase"""
        return submission_event.phase.value in ['setup', 'locked_in']
    
    def _detect_finish_phase(self, submission_event, frame: np.ndarray) -> bool:
        """Detect if submission is in finish phase"""
        return submission_event.phase.value in ['submission', 'completed']
    
    def _analyze_anatomical_correctness(self, technique: SubmissionTechnique, submission_event, frame: np.ndarray) -> float:
        """Analyze anatomical correctness of the technique"""
        # Simplified scoring based on confidence and detected body parts
        base_score = submission_event.confidence
        
        # Check if correct body parts are involved
        expected_parts = set(technique.body_parts_involved)
        detected_parts = set(submission_event.body_parts_involved)
        
        overlap = len(expected_parts.intersection(detected_parts))
        total = len(expected_parts.union(detected_parts))
        
        anatomical_score = (overlap / total) if total > 0 else 0.5
        
        return (base_score + anatomical_score) / 2
    
    def _check_rule_compliance(self, technique: SubmissionTechnique, match_context: Dict[str, Any]) -> bool:
        """Check if technique complies with competition rules"""
        if not match_context:
            return True
        
        belt_level = match_context.get('belt_level', 'black')
        return belt_level in technique.ibjjf_legal_belts
    
    def _estimate_success_rate(self, technique: SubmissionTechnique, submission_event, match_context: Dict[str, Any]) -> float:
        """Estimate success rate of the submission attempt"""
        base_rate = 0.3  # Base success rate
        
        # Adjust based on confidence
        confidence_factor = submission_event.confidence
        
        # Adjust based on technique difficulty
        difficulty_factor = 1.0 - (technique.difficulty.value - 1) * 0.1
        
        # Adjust based on duration
        if submission_event.duration > 0:
            min_duration, max_duration = technique.typical_duration
            if min_duration <= submission_event.duration <= max_duration:
                duration_factor = 1.0
            else:
                duration_factor = 0.7
        else:
            duration_factor = 0.8
        
        return min(1.0, base_rate + confidence_factor * difficulty_factor * duration_factor)
    
    def get_technique_database(self) -> Dict[str, SubmissionTechnique]:
        """Get the complete technique database"""
        return self.techniques.copy()
    
    def get_categorization_stats(self) -> Dict[str, Any]:
        """Get categorization statistics"""
        return {
            'total_categorizations': sum(self.categorization_stats.values()),
            'technique_breakdown': dict(self.categorization_stats),
            'family_breakdown': dict(self.technique_frequency),
            'most_common_technique': max(self.categorization_stats.items(), key=lambda x: x[1])[0] if self.categorization_stats else 'None'
        }
    
    def search_techniques(self, query: str, filters: Dict[str, Any] = None) -> List[SubmissionTechnique]:
        """Search techniques by name, family, or other criteria"""
        results = []
        query_lower = query.lower()
        
        for technique in self.techniques.values():
            # Search in name and alternative names
            if (query_lower in technique.name.lower() or
                any(query_lower in alt.lower() for alt in technique.alternative_names)):
                
                # Apply filters if provided
                if filters:
                    if 'family' in filters and technique.family != filters['family']:
                        continue
                    if 'difficulty' in filters and technique.difficulty != filters['difficulty']:
                        continue
                    if 'belt_level' in filters and filters['belt_level'] not in technique.ibjjf_legal_belts:
                        continue
                
                results.append(technique)
        
        return results

class PositionAnalyzer:
    """Analyzes grappling positions from video frames"""
    
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
    
    def analyze_position(self, frame: np.ndarray) -> Optional[PositionFamily]:
        """Analyze the current grappling position"""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return None
            
            landmarks = results.pose_landmarks.landmark
            
            # Simplified position detection based on body orientation
            # This would require much more sophisticated analysis in practice
            
            # Check for back control (horizontal alignment)
            nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            
            shoulder_alignment = abs(left_shoulder.y - right_shoulder.y)
            
            if shoulder_alignment < 0.05:  # Very horizontal
                return PositionFamily.BACK_CONTROL
            
            # Check for guard position (legs involved)
            left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
            right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]
            
            if left_knee.y < nose.y or right_knee.y < nose.y:
                return PositionFamily.GUARD
            
            # Default to guard
            return PositionFamily.GUARD
            
        except Exception as e:
            logging.getLogger(__name__).error(f"Error analyzing position: {e}")
            return None

# Global categorizer instance
submission_categorizer = SubmissionCategorizer()

def initialize_submission_categorization() -> SubmissionCategorizer:
    """Initialize the submission categorization system"""
    global submission_categorizer
    submission_categorizer = SubmissionCategorizer()
    return submission_categorizer