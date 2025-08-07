#!/usr/bin/env python3
"""
Gi Color Detection System
Advanced detection and classification of gi colors (primarily blue vs white) for BJJ matches
"""

import cv2
import numpy as np
import time
import threading
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, deque
import json
import logging
from sklearn.cluster import KMeans
import mediapipe as mp

class GiColor(Enum):
    WHITE = "white"
    BLUE = "blue"
    BLACK = "black"
    UNKNOWN = "unknown"

class FighterPosition(Enum):
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"
    UNKNOWN = "unknown"

@dataclass
class ColorRegion:
    region_name: str
    bounding_box: Tuple[int, int, int, int]  # (x, y, width, height)
    dominant_color: GiColor
    confidence: float
    color_distribution: Dict[GiColor, float]
    pixel_count: int

@dataclass
class FighterColorProfile:
    fighter_id: str
    position: FighterPosition
    primary_gi_color: GiColor
    confidence: float
    color_regions: List[ColorRegion] = field(default_factory=list)
    consistency_score: float = 0.0
    last_updated: float = 0.0
    detection_history: List[Tuple[float, GiColor, float]] = field(default_factory=list)

@dataclass
class ColorDetectionResult:
    timestamp: float
    frame_number: int
    fighter_profiles: List[FighterColorProfile]
    match_color_assignment: Dict[str, GiColor]  # fighter_id -> color
    confidence_score: float
    processing_time: float

class GiColorDetector:
    """Advanced gi color detection and fighter identification system"""
    
    def __init__(self):
        # MediaPipe components for pose detection
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Color detection parameters
        self.color_ranges = self._initialize_color_ranges()
        
        # Fighter tracking
        self.fighter_profiles = {}  # fighter_id -> FighterColorProfile
        self.detection_history = deque(maxlen=100)
        
        # Detection parameters
        self.detection_confidence_threshold = 0.7
        self.consistency_window = 10  # frames to consider for consistency
        self.color_regions = ['torso', 'arms', 'legs']  # Body regions to analyze
        
        # Performance metrics
        self.total_detections = 0
        self.successful_detections = 0
        self.processing_times = deque(maxlen=100)
        
        # Threading for real-time processing
        self.processing_lock = threading.RLock()
        self.background_thread = None
        self.running = False
        
        self.logger = logging.getLogger(__name__)
    
    def _initialize_color_ranges(self) -> Dict[GiColor, Dict[str, Any]]:
        """Initialize color detection ranges for different gi colors"""
        return {
            GiColor.WHITE: {
                'hsv_lower': np.array([0, 0, 180]),     # High brightness, low saturation
                'hsv_upper': np.array([180, 30, 255]),
                'rgb_center': np.array([240, 240, 240]),
                'rgb_tolerance': 40,
                'brightness_threshold': 180
            },
            GiColor.BLUE: {
                'hsv_lower': np.array([100, 50, 50]),   # Blue hue range
                'hsv_upper': np.array([130, 255, 255]),
                'rgb_center': np.array([50, 100, 200]),
                'rgb_tolerance': 60,
                'brightness_threshold': 80
            },
            GiColor.BLACK: {
                'hsv_lower': np.array([0, 0, 0]),       # Very low brightness
                'hsv_upper': np.array([180, 255, 70]),  # Increased upper bound for black detection
                'rgb_center': np.array([40, 40, 40]),   # Slightly higher for better detection
                'rgb_tolerance': 50,                    # Increased tolerance for black variations
                'brightness_threshold': 70              # Increased threshold for dark gis
            }
        }
    
    def detect_gi_colors(self, frame: np.ndarray, frame_number: int = 0) -> ColorDetectionResult:
        """Detect gi colors in a video frame"""
        start_time = time.time()
        
        try:
            with self.processing_lock:
                # Convert frame to different color spaces
                hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect poses to identify fighter regions
                pose_results = self._detect_poses(rgb_frame)
                
                # Extract fighter regions based on poses
                fighter_regions = self._extract_fighter_regions(frame, pose_results)
                
                # Analyze colors in each fighter region
                fighter_profiles = []
                for region_data in fighter_regions:
                    profile = self._analyze_fighter_colors(
                        frame, hsv_frame, region_data, frame_number
                    )
                    if profile:
                        fighter_profiles.append(profile)
                
                # Assign colors to fighters
                color_assignment = self._assign_fighter_colors(fighter_profiles)
                
                # Calculate overall confidence
                confidence_score = self._calculate_overall_confidence(fighter_profiles)
                
                # Update tracking history
                self._update_tracking_history(fighter_profiles, frame_number)
                
                processing_time = time.time() - start_time
                self.processing_times.append(processing_time)
                
                # Create result
                result = ColorDetectionResult(
                    timestamp=time.time(),
                    frame_number=frame_number,
                    fighter_profiles=fighter_profiles,
                    match_color_assignment=color_assignment,
                    confidence_score=confidence_score,
                    processing_time=processing_time
                )
                
                self.detection_history.append(result)
                self.total_detections += 1
                
                if confidence_score > self.detection_confidence_threshold:
                    self.successful_detections += 1
                
                self.logger.debug(f"Detected gi colors: {color_assignment} (confidence: {confidence_score:.2f})")
                
                return result
                
        except Exception as e:
            self.logger.error(f"Error detecting gi colors: {e}")
            
            # Return empty result on error
            return ColorDetectionResult(
                timestamp=time.time(),
                frame_number=frame_number,
                fighter_profiles=[],
                match_color_assignment={},
                confidence_score=0.0,
                processing_time=time.time() - start_time
            )
    
    def _detect_poses(self, rgb_frame: np.ndarray) -> Any:
        """Detect poses in the frame using MediaPipe"""
        try:
            with self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ) as pose:
                results = pose.process(rgb_frame)
                return results
        except Exception as e:
            self.logger.error(f"Error detecting poses: {e}")
            return None
    
    def _extract_fighter_regions(self, frame: np.ndarray, pose_results: Any) -> List[Dict[str, Any]]:
        """Extract fighter regions from pose detection results"""
        regions = []
        
        try:
            if not pose_results or not pose_results.pose_landmarks:
                return regions
            
            h, w, _ = frame.shape
            landmarks = pose_results.pose_landmarks.landmark
            
            # Calculate bounding box for the detected person
            x_coords = [int(lm.x * w) for lm in landmarks if lm.visibility > 0.5]
            y_coords = [int(lm.y * h) for lm in landmarks if lm.visibility > 0.5]
            
            if not x_coords or not y_coords:
                return regions
            
            x_min, x_max = max(0, min(x_coords) - 20), min(w, max(x_coords) + 20)
            y_min, y_max = max(0, min(y_coords) - 20), min(h, max(y_coords) + 20)
            
            # Determine fighter position (left, right, center)
            center_x = (x_min + x_max) // 2
            if center_x < w // 3:
                position = FighterPosition.LEFT
            elif center_x > 2 * w // 3:
                position = FighterPosition.RIGHT
            else:
                position = FighterPosition.CENTER
            
            # Extract different body regions
            torso_region = self._extract_torso_region(landmarks, frame.shape, x_min, x_max, y_min, y_max)
            arm_regions = self._extract_arm_regions(landmarks, frame.shape, x_min, x_max, y_min, y_max)
            leg_regions = self._extract_leg_regions(landmarks, frame.shape, x_min, x_max, y_min, y_max)
            
            regions.append({
                'fighter_id': f"fighter_{position.value}_{int(time.time())}",
                'position': position,
                'full_bbox': (x_min, y_min, x_max - x_min, y_max - y_min),
                'torso_region': torso_region,
                'arm_regions': arm_regions,
                'leg_regions': leg_regions,
                'landmarks': landmarks
            })
            
        except Exception as e:
            self.logger.error(f"Error extracting fighter regions: {e}")
        
        return regions
    
    def _extract_torso_region(self, landmarks, frame_shape, x_min, x_max, y_min, y_max) -> Tuple[int, int, int, int]:
        """Extract torso region coordinates"""
        try:
            h, w = frame_shape[:2]
            
            # Use shoulder and hip landmarks to define torso
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
            
            # Calculate torso bounding box
            torso_x_min = max(0, int(min(left_shoulder.x, right_shoulder.x) * w) - 10)
            torso_x_max = min(w, int(max(left_shoulder.x, right_shoulder.x) * w) + 10)
            torso_y_min = max(0, int(min(left_shoulder.y, right_shoulder.y) * h) - 10)
            torso_y_max = min(h, int(max(left_hip.y, right_hip.y) * h) + 10)
            
            return (torso_x_min, torso_y_min, torso_x_max - torso_x_min, torso_y_max - torso_y_min)
            
        except Exception:
            # Fallback to center region
            center_x = (x_min + x_max) // 2
            center_y = (y_min + y_max) // 2
            return (center_x - 50, center_y - 50, 100, 100)
    
    def _extract_arm_regions(self, landmarks, frame_shape, x_min, x_max, y_min, y_max) -> List[Tuple[int, int, int, int]]:
        """Extract arm regions coordinates"""
        arm_regions = []
        
        try:
            h, w = frame_shape[:2]
            
            # Left arm
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            left_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW]
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            
            if left_shoulder.visibility > 0.5 and left_elbow.visibility > 0.5:
                arm_x_min = max(0, int(min(left_shoulder.x, left_elbow.x, left_wrist.x) * w) - 15)
                arm_x_max = min(w, int(max(left_shoulder.x, left_elbow.x, left_wrist.x) * w) + 15)
                arm_y_min = max(0, int(min(left_shoulder.y, left_elbow.y, left_wrist.y) * h) - 15)
                arm_y_max = min(h, int(max(left_shoulder.y, left_elbow.y, left_wrist.y) * h) + 15)
                
                arm_regions.append((arm_x_min, arm_y_min, arm_x_max - arm_x_min, arm_y_max - arm_y_min))
            
            # Right arm
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            right_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            
            if right_shoulder.visibility > 0.5 and right_elbow.visibility > 0.5:
                arm_x_min = max(0, int(min(right_shoulder.x, right_elbow.x, right_wrist.x) * w) - 15)
                arm_x_max = min(w, int(max(right_shoulder.x, right_elbow.x, right_wrist.x) * w) + 15)
                arm_y_min = max(0, int(min(right_shoulder.y, right_elbow.y, right_wrist.y) * h) - 15)
                arm_y_max = min(h, int(max(right_shoulder.y, right_elbow.y, right_wrist.y) * h) + 15)
                
                arm_regions.append((arm_x_min, arm_y_min, arm_x_max - arm_x_min, arm_y_max - arm_y_min))
                
        except Exception:
            pass  # Return whatever regions we could extract
        
        return arm_regions
    
    def _extract_leg_regions(self, landmarks, frame_shape, x_min, x_max, y_min, y_max) -> List[Tuple[int, int, int, int]]:
        """Extract leg regions coordinates"""
        leg_regions = []
        
        try:
            h, w = frame_shape[:2]
            
            # Left leg
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
            left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
            left_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE]
            
            if left_hip.visibility > 0.5 and left_knee.visibility > 0.5:
                leg_x_min = max(0, int(min(left_hip.x, left_knee.x, left_ankle.x) * w) - 20)
                leg_x_max = min(w, int(max(left_hip.x, left_knee.x, left_ankle.x) * w) + 20)
                leg_y_min = max(0, int(min(left_hip.y, left_knee.y, left_ankle.y) * h) - 10)
                leg_y_max = min(h, int(max(left_hip.y, left_knee.y, left_ankle.y) * h) + 10)
                
                leg_regions.append((leg_x_min, leg_y_min, leg_x_max - leg_x_min, leg_y_max - leg_y_min))
            
            # Right leg
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
            right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]
            right_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE]
            
            if right_hip.visibility > 0.5 and right_knee.visibility > 0.5:
                leg_x_min = max(0, int(min(right_hip.x, right_knee.x, right_ankle.x) * w) - 20)
                leg_x_max = min(w, int(max(right_hip.x, right_knee.x, right_ankle.x) * w) + 20)
                leg_y_min = max(0, int(min(right_hip.y, right_knee.y, right_ankle.y) * h) - 10)
                leg_y_max = min(h, int(max(right_hip.y, right_knee.y, right_ankle.y) * h) + 10)
                
                leg_regions.append((leg_x_min, leg_y_min, leg_x_max - leg_x_min, leg_y_max - leg_y_min))
                
        except Exception:
            pass  # Return whatever regions we could extract
        
        return leg_regions
    
    def _analyze_fighter_colors(self, frame: np.ndarray, hsv_frame: np.ndarray, region_data: Dict[str, Any], frame_number: int) -> Optional[FighterColorProfile]:
        """Analyze colors in a fighter's region"""
        try:
            fighter_id = region_data['fighter_id']
            position = region_data['position']
            
            # Analyze different body regions
            color_regions = []
            
            # Torso analysis (most important for gi color)
            torso_bbox = region_data['torso_region']
            torso_color = self._analyze_region_color(frame, hsv_frame, torso_bbox, 'torso')
            if torso_color:
                color_regions.append(torso_color)
            
            # Arm analysis
            for i, arm_bbox in enumerate(region_data['arm_regions']):
                arm_color = self._analyze_region_color(frame, hsv_frame, arm_bbox, f'arm_{i}')
                if arm_color:
                    color_regions.append(arm_color)
            
            # Leg analysis
            for i, leg_bbox in enumerate(region_data['leg_regions']):
                leg_color = self._analyze_region_color(frame, hsv_frame, leg_bbox, f'leg_{i}')
                if leg_color:
                    color_regions.append(leg_color)
            
            if not color_regions:
                return None
            
            # Determine primary gi color
            primary_color, confidence = self._determine_primary_color(color_regions)
            
            # Calculate consistency score
            consistency_score = self._calculate_consistency_score(fighter_id, primary_color)
            
            # Create fighter profile
            profile = FighterColorProfile(
                fighter_id=fighter_id,
                position=position,
                primary_gi_color=primary_color,
                confidence=confidence,
                color_regions=color_regions,
                consistency_score=consistency_score,
                last_updated=time.time()
            )
            
            # Update detection history
            profile.detection_history.append((time.time(), primary_color, confidence))
            if len(profile.detection_history) > 20:  # Keep last 20 detections
                profile.detection_history.pop(0)
            
            return profile
            
        except Exception as e:
            self.logger.error(f"Error analyzing fighter colors: {e}")
            return None
    
    def _analyze_region_color(self, frame: np.ndarray, hsv_frame: np.ndarray, bbox: Tuple[int, int, int, int], region_name: str) -> Optional[ColorRegion]:
        """Analyze color in a specific region"""
        try:
            x, y, w, h = bbox
            
            # Extract region
            if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
                return None
            
            region = frame[y:y+h, x:x+w]
            hsv_region = hsv_frame[y:y+h, x:x+w]
            
            if region.size == 0:
                return None
            
            # Analyze color distribution
            color_distribution = {}
            pixel_count = region.shape[0] * region.shape[1]
            
            for gi_color, color_params in self.color_ranges.items():
                mask = cv2.inRange(hsv_region, color_params['hsv_lower'], color_params['hsv_upper'])
                color_pixels = cv2.countNonZero(mask)
                color_distribution[gi_color] = color_pixels / pixel_count
            
            # Determine dominant color
            dominant_color = max(color_distribution, key=color_distribution.get)
            dominant_confidence = color_distribution[dominant_color]
            
            # Additional validation using RGB clustering
            rgb_validation = self._validate_color_with_clustering(region, dominant_color)
            final_confidence = (dominant_confidence + rgb_validation) / 2
            
            return ColorRegion(
                region_name=region_name,
                bounding_box=bbox,
                dominant_color=dominant_color,
                confidence=final_confidence,
                color_distribution=color_distribution,
                pixel_count=pixel_count
            )
            
        except Exception as e:
            self.logger.error(f"Error analyzing region color: {e}")
            return None
    
    def _validate_color_with_clustering(self, region: np.ndarray, predicted_color: GiColor) -> float:
        """Validate color prediction using K-means clustering"""
        try:
            # Reshape region for clustering
            pixels = region.reshape(-1, 3)
            
            # Sample pixels if region is too large
            if len(pixels) > 1000:
                indices = np.random.choice(len(pixels), 1000, replace=False)
                pixels = pixels[indices]
            
            if len(pixels) < 10:
                return 0.5  # Not enough pixels
            
            # Perform K-means clustering
            kmeans = KMeans(n_clusters=min(3, len(np.unique(pixels, axis=0))), random_state=42)
            kmeans.fit(pixels)
            
            # Find the most prominent cluster
            labels, counts = np.unique(kmeans.labels_, return_counts=True)
            dominant_cluster = labels[np.argmax(counts)]
            dominant_center = kmeans.cluster_centers_[dominant_cluster]
            
            # Compare with expected color
            expected_rgb = self.color_ranges[predicted_color]['rgb_center']
            distance = np.linalg.norm(dominant_center - expected_rgb)
            
            # Convert distance to confidence (lower distance = higher confidence)
            max_distance = 200  # Maximum expected RGB distance
            confidence = max(0.0, 1.0 - (distance / max_distance))
            
            return confidence
            
        except Exception as e:
            self.logger.error(f"Error in color clustering validation: {e}")
            return 0.5
    
    def _determine_primary_color(self, color_regions: List[ColorRegion]) -> Tuple[GiColor, float]:
        """Determine primary gi color from multiple regions"""
        if not color_regions:
            return GiColor.UNKNOWN, 0.0
        
        # Weight torso region more heavily
        weighted_scores = defaultdict(float)
        total_weight = 0
        
        for region in color_regions:
            weight = 3.0 if region.region_name == 'torso' else 1.0  # Torso is 3x more important
            
            for color, distribution in region.color_distribution.items():
                weighted_scores[color] += distribution * weight * region.confidence
            
            total_weight += weight
        
        if total_weight == 0:
            return GiColor.UNKNOWN, 0.0
        
        # Normalize scores
        for color in weighted_scores:
            weighted_scores[color] /= total_weight
        
        primary_color = max(weighted_scores, key=weighted_scores.get)
        confidence = weighted_scores[primary_color]
        
        return primary_color, confidence
    
    def _calculate_consistency_score(self, fighter_id: str, current_color: GiColor) -> float:
        """Calculate consistency score based on detection history"""
        if fighter_id not in self.fighter_profiles:
            return 0.0
        
        profile = self.fighter_profiles[fighter_id]
        history = profile.detection_history[-self.consistency_window:]
        
        if len(history) < 2:
            return 0.0
        
        consistent_detections = sum(1 for _, color, _ in history if color == current_color)
        return consistent_detections / len(history)
    
    def _assign_fighter_colors(self, fighter_profiles: List[FighterColorProfile]) -> Dict[str, GiColor]:
        """Assign colors to fighters ensuring no duplicates"""
        assignment = {}
        
        # Sort profiles by confidence
        sorted_profiles = sorted(fighter_profiles, key=lambda p: p.confidence, reverse=True)
        used_colors = set()
        
        for profile in sorted_profiles:
            color = profile.primary_gi_color
            
            # If color is already used, try to find an alternative
            if color in used_colors and color != GiColor.UNKNOWN:
                # Find the next best color for this fighter
                alternative_colors = [GiColor.WHITE, GiColor.BLUE, GiColor.BLACK]
                for alt_color in alternative_colors:
                    if alt_color not in used_colors:
                        color = alt_color
                        break
                else:
                    color = GiColor.UNKNOWN
            
            assignment[profile.fighter_id] = color
            if color != GiColor.UNKNOWN:
                used_colors.add(color)
        
        return assignment
    
    def _calculate_overall_confidence(self, fighter_profiles: List[FighterColorProfile]) -> float:
        """Calculate overall confidence score for the detection"""
        if not fighter_profiles:
            return 0.0
        
        total_confidence = sum(profile.confidence * profile.consistency_score 
                              for profile in fighter_profiles)
        max_possible = len(fighter_profiles)
        
        return total_confidence / max_possible if max_possible > 0 else 0.0
    
    def _update_tracking_history(self, fighter_profiles: List[FighterColorProfile], frame_number: int):
        """Update fighter tracking history"""
        for profile in fighter_profiles:
            self.fighter_profiles[profile.fighter_id] = profile
    
    def get_current_fighter_colors(self) -> Dict[str, GiColor]:
        """Get current fighter color assignments"""
        with self.processing_lock:
            if not self.detection_history:
                return {}
            
            latest_result = self.detection_history[-1]
            return latest_result.match_color_assignment.copy()
    
    def get_detection_statistics(self) -> Dict[str, Any]:
        """Get color detection statistics"""
        with self.processing_lock:
            success_rate = (self.successful_detections / self.total_detections * 100) if self.total_detections > 0 else 0
            avg_processing_time = sum(self.processing_times) / len(self.processing_times) if self.processing_times else 0
            
            return {
                'total_detections': self.total_detections,
                'successful_detections': self.successful_detections,
                'success_rate': success_rate,
                'average_processing_time': avg_processing_time,
                'tracked_fighters': len(self.fighter_profiles),
                'confidence_threshold': self.detection_confidence_threshold
            }
    
    def get_fighter_color_history(self, fighter_id: str) -> List[Tuple[float, GiColor, float]]:
        """Get color detection history for a specific fighter"""
        with self.processing_lock:
            if fighter_id in self.fighter_profiles:
                return self.fighter_profiles[fighter_id].detection_history.copy()
            return []
    
    def set_detection_parameters(self, **params):
        """Update detection parameters"""
        with self.processing_lock:
            if 'confidence_threshold' in params:
                self.detection_confidence_threshold = params['confidence_threshold']
            if 'consistency_window' in params:
                self.consistency_window = params['consistency_window']
            
            self.logger.info(f"Updated detection parameters: {params}")

# Global detector instance
gi_color_detector = GiColorDetector()

def initialize_gi_color_detection() -> GiColorDetector:
    """Initialize the gi color detection system"""
    global gi_color_detector
    gi_color_detector = GiColorDetector()
    return gi_color_detector