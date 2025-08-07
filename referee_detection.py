"""
Referee vs Competitor Detection System
Distinguishes referee from fighters in BJJ matches
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

@dataclass
class Person:
    """Represents a detected person"""
    role: str  # 'referee', 'fighter1', 'fighter2'
    position: Tuple[int, int]  # Center position
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    confidence: float
    gi_color: Optional[str] = None  # 'blue', 'white', 'black'
    has_bracelet: bool = False
    arm_raised: bool = False

class RefereeDetector:
    """
    Detects and distinguishes referee from competitors
    
    Key differences:
    - Referee: Black shirt/gi, may have colored bracelet, standing upright
    - Fighters: Blue or white gi, on ground or grappling position
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Initialize MediaPipe
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Detection parameters
        self.min_person_area = 5000  # Minimum pixels for person detection
        
    def detect_people(self, frame: np.ndarray) -> List[Person]:
        """
        Detect all people in frame and classify their roles
        
        Returns:
            List of Person objects with role classifications
        """
        people = []
        
        try:
            # Convert to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]
            
            # Detect poses
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return people
            
            # Get segmentation mask if available
            segmentation_mask = None
            if results.segmentation_mask is not None:
                segmentation_mask = results.segmentation_mask
            
            # Analyze main person (MediaPipe detects one at a time)
            person = self._analyze_person(frame, results.pose_landmarks, segmentation_mask)
            if person:
                people.append(person)
            
            # For multiple people, we'd need to run detection multiple times
            # or use a different approach (YOLO, etc.)
            
            # Try to detect additional people using color segmentation
            additional_people = self._detect_by_gi_color(frame, segmentation_mask)
            people.extend(additional_people)
            
        except Exception as e:
            self.logger.error(f"Error detecting people: {e}")
        
        return people
    
    def _analyze_person(self, frame: np.ndarray, landmarks, mask) -> Optional[Person]:
        """Analyze a single person's characteristics"""
        
        h, w = frame.shape[:2]
        
        # Get bounding box from landmarks
        x_coords = [landmark.x * w for landmark in landmarks.landmark]
        y_coords = [landmark.y * h for landmark in landmarks.landmark]
        
        x_min = int(min(x_coords))
        x_max = int(max(x_coords))
        y_min = int(min(y_coords))
        y_max = int(max(y_coords))
        
        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        center = (int((x_min + x_max) / 2), int((y_min + y_max) / 2))
        
        # Analyze posture
        is_standing = self._is_standing(landmarks)
        arm_raised = self._has_arm_raised(landmarks)
        
        # Detect gi/shirt color
        gi_color = self._detect_gi_color(frame, bbox, mask)
        
        # Detect bracelet/watch
        has_bracelet = self._detect_bracelet(frame, landmarks, w, h)
        
        # Classify role
        role = self._classify_role(is_standing, gi_color, has_bracelet, arm_raised)
        
        return Person(
            role=role,
            position=center,
            bbox=bbox,
            confidence=0.8,
            gi_color=gi_color,
            has_bracelet=has_bracelet,
            arm_raised=arm_raised
        )
    
    def _is_standing(self, landmarks) -> bool:
        """Check if person is standing upright"""
        
        # Compare hip and shoulder positions
        left_hip = landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_HIP]
        left_shoulder = landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        
        # Standing if shoulders are above hips
        hip_y = (left_hip.y + right_hip.y) / 2
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        
        return shoulder_y < hip_y - 0.1  # Significant difference
    
    def _has_arm_raised(self, landmarks) -> bool:
        """Check if person has arm raised (referee gesture)"""
        
        left_wrist = landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_WRIST]
        right_wrist = landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_WRIST]
        left_shoulder = landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        
        # Check if either wrist is above shoulder
        left_raised = left_wrist.y < left_shoulder.y
        right_raised = right_wrist.y < right_shoulder.y
        
        return left_raised or right_raised
    
    def _detect_gi_color(self, frame: np.ndarray, bbox: Tuple, mask) -> str:
        """Detect the color of the person's gi/shirt"""
        
        x, y, w, h = bbox
        
        # Extract torso region
        torso_y = y + int(h * 0.2)  # Skip head area
        torso_h = int(h * 0.4)  # Middle portion
        
        torso_region = frame[torso_y:torso_y+torso_h, x:x+w]
        
        if torso_region.size == 0:
            return 'unknown'
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(torso_region, cv2.COLOR_BGR2HSV)
        
        # Define color ranges
        # Blue gi
        blue_lower = np.array([100, 50, 50])
        blue_upper = np.array([130, 255, 255])
        
        # White gi
        white_lower = np.array([0, 0, 200])
        white_upper = np.array([180, 30, 255])
        
        # Black (referee)
        black_lower = np.array([0, 0, 0])
        black_upper = np.array([180, 255, 50])
        
        # Count pixels for each color
        blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)
        white_mask = cv2.inRange(hsv, white_lower, white_upper)
        black_mask = cv2.inRange(hsv, black_lower, black_upper)
        
        blue_pixels = np.sum(blue_mask > 0)
        white_pixels = np.sum(white_mask > 0)
        black_pixels = np.sum(black_mask > 0)
        
        # Determine dominant color
        max_pixels = max(blue_pixels, white_pixels, black_pixels)
        
        if max_pixels == blue_pixels and blue_pixels > torso_region.size * 0.1:
            return 'blue'
        elif max_pixels == white_pixels and white_pixels > torso_region.size * 0.1:
            return 'white'
        elif max_pixels == black_pixels and black_pixels > torso_region.size * 0.1:
            return 'black'
        
        return 'unknown'
    
    def _detect_bracelet(self, frame: np.ndarray, landmarks, w: int, h: int) -> bool:
        """Detect if person has colored bracelet (referee indicator)"""
        
        try:
            # Get wrist positions
            left_wrist = landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            
            # Check both wrists for colored objects
            wrist_positions = [
                (int(left_wrist.x * w), int(left_wrist.y * h)),
                (int(right_wrist.x * w), int(right_wrist.y * h))
            ]
            
            for wrist_x, wrist_y in wrist_positions:
                # Extract wrist region
                size = 50
                x1 = max(0, wrist_x - size)
                y1 = max(0, wrist_y - size)
                x2 = min(w, wrist_x + size)
                y2 = min(h, wrist_y + size)
                
                wrist_region = frame[y1:y2, x1:x2]
                
                if wrist_region.size == 0:
                    continue
                
                # Look for bright colors (bracelet)
                hsv = cv2.cvtColor(wrist_region, cv2.COLOR_BGR2HSV)
                
                # Red bracelet
                red_lower1 = np.array([0, 100, 100])
                red_upper1 = np.array([10, 255, 255])
                red_lower2 = np.array([170, 100, 100])
                red_upper2 = np.array([180, 255, 255])
                
                red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
                red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
                red_mask = red_mask1 | red_mask2
                
                if np.sum(red_mask > 0) > wrist_region.size * 0.05:
                    return True
                
                # Yellow bracelet
                yellow_lower = np.array([20, 100, 100])
                yellow_upper = np.array([30, 255, 255])
                yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
                
                if np.sum(yellow_mask > 0) > wrist_region.size * 0.05:
                    return True
                    
        except Exception as e:
            self.logger.debug(f"Bracelet detection error: {e}")
        
        return False
    
    def _classify_role(self, is_standing: bool, gi_color: str, 
                       has_bracelet: bool, arm_raised: bool) -> str:
        """Classify person's role based on characteristics"""
        
        # Strong referee indicators
        referee_score = 0
        
        if gi_color == 'black':
            referee_score += 3
        
        if has_bracelet:
            referee_score += 2
        
        if is_standing:
            referee_score += 2
        
        if arm_raised:
            referee_score += 1
        
        # Classify
        if referee_score >= 4:
            return 'referee'
        elif gi_color == 'blue':
            return 'fighter1'  # Blue gi fighter
        elif gi_color == 'white':
            return 'fighter2'  # White gi fighter
        else:
            # Default based on position
            return 'unknown'
    
    def _detect_by_gi_color(self, frame: np.ndarray, existing_mask) -> List[Person]:
        """Detect additional people by gi color segmentation"""
        
        people = []
        
        # This would require more sophisticated multi-person detection
        # For now, returning empty list
        
        return people
    
    def track_referee(self, frame: np.ndarray) -> Optional[Person]:
        """
        Track the referee specifically
        
        Returns:
            Person object for referee if found, None otherwise
        """
        
        people = self.detect_people(frame)
        
        # Find referee
        for person in people:
            if person.role == 'referee':
                return person
        
        # If no clear referee, look for standing person with raised arm
        for person in people:
            if person.arm_raised and person.role != 'fighter1' and person.role != 'fighter2':
                person.role = 'referee'  # Reclassify
                return person
        
        return None
    
    def get_fighter_positions(self, frame: np.ndarray) -> Dict[str, Optional[Person]]:
        """
        Get positions of both fighters
        
        Returns:
            Dictionary with 'fighter1' and 'fighter2' Person objects
        """
        
        people = self.detect_people(frame)
        
        result = {
            'fighter1': None,
            'fighter2': None
        }
        
        for person in people:
            if person.role == 'fighter1':
                result['fighter1'] = person
            elif person.role == 'fighter2':
                result['fighter2'] = person
        
        return result

# Global instance
referee_detector = RefereeDetector()