#!/usr/bin/env python3
"""
Belt Level Detection System
Advanced detection and classification of belt levels in BJJ matches
"""

import cv2
import numpy as np
import time
import threading
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, deque
import json
import logging
from sklearn.cluster import KMeans
import mediapipe as mp

class BeltLevel(Enum):
    WHITE = "white"
    BLUE = "blue" 
    PURPLE = "purple"
    BROWN = "brown"
    BLACK = "black"
    CORAL = "coral"  # 7th/8th degree
    RED = "red"      # 9th/10th degree
    UNKNOWN = "unknown"

class BeltStripe(Enum):
    NONE = 0
    ONE = 1
    TWO = 2
    THREE = 3
    FOUR = 4

@dataclass
class BeltRegion:
    region_name: str
    bounding_box: Tuple[int, int, int, int]  # (x, y, width, height)
    detected_color: BeltLevel
    confidence: float
    stripe_count: BeltStripe
    stripe_confidence: float
    color_distribution: Dict[BeltLevel, float]
    pixel_count: int

@dataclass
class FighterBeltProfile:
    fighter_id: str
    belt_level: BeltLevel
    stripe_count: BeltStripe
    confidence: float
    belt_regions: List[BeltRegion] = field(default_factory=list)
    consistency_score: float = 0.0
    last_updated: float = 0.0
    detection_history: List[Tuple[float, BeltLevel, BeltStripe, float]] = field(default_factory=list)

@dataclass
class BeltDetectionResult:
    timestamp: float
    frame_number: int
    fighter_profiles: List[FighterBeltProfile]
    match_belt_assignment: Dict[str, Tuple[BeltLevel, BeltStripe]]  # fighter_id -> (belt, stripes)
    confidence_score: float
    processing_time: float

class BeltLevelDetector:
    """Advanced belt level and stripe detection system"""
    
    def __init__(self):
        # MediaPipe components for pose detection
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Belt color detection parameters
        self.belt_color_ranges = self._initialize_belt_color_ranges()
        
        # Fighter tracking
        self.fighter_profiles = {}  # fighter_id -> FighterBeltProfile
        self.detection_history = deque(maxlen=100)
        
        # Detection parameters
        self.detection_confidence_threshold = 0.6
        self.consistency_window = 15  # frames to consider for consistency
        self.belt_region_height_ratio = 0.08  # Belt height as ratio of person height
        
        # Performance metrics
        self.total_detections = 0
        self.successful_detections = 0
        self.processing_times = deque(maxlen=100)
        
        # Threading for real-time processing
        self.processing_lock = threading.RLock()
        self.background_thread = None
        self.running = False
        
        self.logger = logging.getLogger(__name__)
    
    def _initialize_belt_color_ranges(self) -> Dict[BeltLevel, Dict[str, Any]]:
        """Initialize color detection ranges for different belt levels"""
        return {
            BeltLevel.WHITE: {
                'hsv_lower': np.array([0, 0, 200]),     # Very high brightness, low saturation
                'hsv_upper': np.array([180, 50, 255]),
                'rgb_center': np.array([245, 245, 245]),
                'rgb_tolerance': 35,
                'brightness_threshold': 200
            },
            BeltLevel.BLUE: {
                'hsv_lower': np.array([90, 80, 60]),    # Blue hue range
                'hsv_upper': np.array([120, 255, 255]),
                'rgb_center': np.array([30, 80, 180]),
                'rgb_tolerance': 50,
                'brightness_threshold': 70
            },
            BeltLevel.PURPLE: {
                'hsv_lower': np.array([120, 60, 50]),   # Purple hue range
                'hsv_upper': np.array([150, 255, 200]),
                'rgb_center': np.array([100, 50, 150]),
                'rgb_tolerance': 40,
                'brightness_threshold': 60
            },
            BeltLevel.BROWN: {
                'hsv_lower': np.array([8, 50, 40]),     # Brown hue range
                'hsv_upper': np.array([20, 200, 120]),
                'rgb_center': np.array([90, 60, 40]),
                'rgb_tolerance': 35,
                'brightness_threshold': 50
            },
            BeltLevel.BLACK: {
                'hsv_lower': np.array([0, 0, 0]),       # Very low brightness
                'hsv_upper': np.array([180, 255, 60]),
                'rgb_center': np.array([25, 25, 25]),
                'rgb_tolerance': 40,
                'brightness_threshold': 60
            },
            BeltLevel.CORAL: {
                'hsv_lower': np.array([0, 100, 100]),   # Red-orange range
                'hsv_upper': np.array([15, 255, 255]),
                'rgb_center': np.array([220, 100, 80]),
                'rgb_tolerance': 45,
                'brightness_threshold': 80
            },
            BeltLevel.RED: {
                'hsv_lower': np.array([165, 120, 120]), # Pure red range
                'hsv_upper': np.array([180, 255, 255]),
                'rgb_center': np.array([200, 40, 40]),
                'rgb_tolerance': 50,
                'brightness_threshold': 90
            }
        }
    
    def detect_belt_levels(self, frame: np.ndarray, frame_number: int = 0) -> BeltDetectionResult:
        """Detect belt levels in a video frame"""
        start_time = time.time()
        
        try:
            with self.processing_lock:
                # Convert frame to different color spaces
                hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect poses to identify fighter regions
                pose_results = self._detect_poses(rgb_frame)
                
                # Extract belt regions from poses
                belt_regions = self._extract_belt_regions(frame, pose_results)
                
                # Analyze belt colors and stripes in each region
                fighter_profiles = []
                for region_data in belt_regions:
                    profile = self._analyze_fighter_belt(
                        frame, hsv_frame, region_data, frame_number
                    )
                    if profile:
                        fighter_profiles.append(profile)
                
                # Assign belt levels to fighters
                belt_assignment = self._assign_fighter_belts(fighter_profiles)
                
                # Calculate overall confidence
                confidence_score = self._calculate_overall_confidence(fighter_profiles)
                
                # Update tracking history
                self._update_tracking_history(fighter_profiles, frame_number)
                
                processing_time = time.time() - start_time
                self.processing_times.append(processing_time)
                
                # Create result
                result = BeltDetectionResult(
                    timestamp=time.time(),
                    frame_number=frame_number,
                    fighter_profiles=fighter_profiles,
                    match_belt_assignment=belt_assignment,
                    confidence_score=confidence_score,
                    processing_time=processing_time
                )
                
                self.detection_history.append(result)
                self.total_detections += 1
                
                if confidence_score > self.detection_confidence_threshold:
                    self.successful_detections += 1
                
                self.logger.debug(f"Detected belt levels: {belt_assignment} (confidence: {confidence_score:.2f})")
                
                return result
                
        except Exception as e:
            self.logger.error(f"Error detecting belt levels: {e}")
            
            # Return empty result on error
            return BeltDetectionResult(
                timestamp=time.time(),
                frame_number=frame_number,
                fighter_profiles=[],
                match_belt_assignment={},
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
    
    def _extract_belt_regions(self, frame: np.ndarray, pose_results: Any) -> List[Dict[str, Any]]:
        """Extract belt regions from pose detection results"""
        regions = []
        
        try:
            if not pose_results or not pose_results.pose_landmarks:
                return regions
            
            h, w, _ = frame.shape
            landmarks = pose_results.pose_landmarks.landmark
            
            # Calculate person bounding box
            x_coords = [int(lm.x * w) for lm in landmarks if lm.visibility > 0.5]
            y_coords = [int(lm.y * h) for lm in landmarks if lm.visibility > 0.5]
            
            if not x_coords or not y_coords:
                return regions
            
            x_min, x_max = max(0, min(x_coords) - 20), min(w, max(x_coords) + 20)
            y_min, y_max = max(0, min(y_coords) - 20), min(h, max(y_coords) + 20)
            
            # Determine fighter position
            center_x = (x_min + x_max) // 2
            if center_x < w // 3:
                position = "left"
            elif center_x > 2 * w // 3:
                position = "right"
            else:
                position = "center"
            
            # Extract belt region based on hip landmarks
            belt_region = self._extract_belt_region_from_hips(landmarks, frame.shape, x_min, x_max, y_min, y_max)
            
            if belt_region:
                regions.append({
                    'fighter_id': f"fighter_{position}_{int(time.time())}",
                    'position': position,
                    'full_bbox': (x_min, y_min, x_max - x_min, y_max - y_min),
                    'belt_region': belt_region,
                    'landmarks': landmarks
                })
            
        except Exception as e:
            self.logger.error(f"Error extracting belt regions: {e}")
        
        return regions
    
    def _extract_belt_region_from_hips(self, landmarks, frame_shape, x_min, x_max, y_min, y_max) -> Optional[Tuple[int, int, int, int]]:
        """Extract belt region coordinates based on hip landmarks"""
        try:
            h, w = frame_shape[:2]
            
            # Get hip landmarks
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
            
            if left_hip.visibility < 0.5 or right_hip.visibility < 0.5:
                return None
            
            # Calculate belt region
            hip_center_x = int((left_hip.x + right_hip.x) / 2 * w)
            hip_center_y = int((left_hip.y + right_hip.y) / 2 * h)
            
            # Belt is typically around the waist, slightly above hips
            belt_y = max(0, hip_center_y - 30)
            
            # Calculate belt region dimensions
            person_width = x_max - x_min
            person_height = y_max - y_min
            
            belt_width = int(person_width * 0.8)  # Belt spans most of the waist
            belt_height = max(15, int(person_height * self.belt_region_height_ratio))
            
            belt_x = max(0, hip_center_x - belt_width // 2)
            belt_x = min(w - belt_width, belt_x)
            belt_y = max(0, min(h - belt_height, belt_y))
            
            return (belt_x, belt_y, belt_width, belt_height)
            
        except Exception as e:
            self.logger.error(f"Error extracting belt region: {e}")
            return None
    
    def _analyze_fighter_belt(self, frame: np.ndarray, hsv_frame: np.ndarray, region_data: Dict[str, Any], frame_number: int) -> Optional[FighterBeltProfile]:
        """Analyze belt level and stripes in a fighter's belt region"""
        try:
            fighter_id = region_data['fighter_id']
            belt_bbox = region_data['belt_region']
            
            if not belt_bbox:
                return None
            
            # Analyze belt color
            belt_region = self._analyze_belt_color(frame, hsv_frame, belt_bbox)
            
            if not belt_region:
                return None
            
            # Detect stripes
            stripe_count, stripe_confidence = self._detect_belt_stripes(frame, belt_bbox)
            
            # Calculate consistency score
            consistency_score = self._calculate_consistency_score(fighter_id, belt_region.detected_color, stripe_count)
            
            # Create fighter belt profile
            profile = FighterBeltProfile(
                fighter_id=fighter_id,
                belt_level=belt_region.detected_color,
                stripe_count=stripe_count,
                confidence=belt_region.confidence,
                belt_regions=[belt_region],
                consistency_score=consistency_score,
                last_updated=time.time()
            )
            
            # Update detection history
            profile.detection_history.append((time.time(), belt_region.detected_color, stripe_count, belt_region.confidence))
            if len(profile.detection_history) > 20:  # Keep last 20 detections
                profile.detection_history.pop(0)
            
            return profile
            
        except Exception as e:
            self.logger.error(f"Error analyzing fighter belt: {e}")
            return None
    
    def _analyze_belt_color(self, frame: np.ndarray, hsv_frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[BeltRegion]:
        """Analyze belt color in a specific region"""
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
            
            for belt_level, color_params in self.belt_color_ranges.items():
                mask = cv2.inRange(hsv_region, color_params['hsv_lower'], color_params['hsv_upper'])
                color_pixels = cv2.countNonZero(mask)
                color_distribution[belt_level] = color_pixels / pixel_count
            
            # Determine dominant color
            dominant_color = max(color_distribution, key=color_distribution.get)
            dominant_confidence = color_distribution[dominant_color]
            
            # Additional validation using RGB clustering
            rgb_validation = self._validate_belt_color_with_clustering(region, dominant_color)
            final_confidence = (dominant_confidence + rgb_validation) / 2
            
            # Additional texture analysis for belt material detection
            texture_score = self._analyze_belt_texture(region)
            final_confidence = (final_confidence + texture_score) / 2
            
            return BeltRegion(
                region_name="belt",
                bounding_box=bbox,
                detected_color=dominant_color,
                confidence=final_confidence,
                stripe_count=BeltStripe.NONE,  # Will be updated later
                stripe_confidence=0.0,
                color_distribution=color_distribution,
                pixel_count=pixel_count
            )
            
        except Exception as e:
            self.logger.error(f"Error analyzing belt color: {e}")
            return None
    
    def _validate_belt_color_with_clustering(self, region: np.ndarray, predicted_color: BeltLevel) -> float:
        """Validate belt color prediction using K-means clustering"""
        try:
            # Reshape region for clustering
            pixels = region.reshape(-1, 3)
            
            # Sample pixels if region is too large
            if len(pixels) > 500:
                indices = np.random.choice(len(pixels), 500, replace=False)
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
            expected_rgb = self.belt_color_ranges[predicted_color]['rgb_center']
            distance = np.linalg.norm(dominant_center - expected_rgb)
            
            # Convert distance to confidence (lower distance = higher confidence)
            max_distance = 150  # Maximum expected RGB distance
            confidence = max(0.0, 1.0 - (distance / max_distance))
            
            return confidence
            
        except Exception as e:
            self.logger.error(f"Error in belt color clustering validation: {e}")
            return 0.5
    
    def _analyze_belt_texture(self, region: np.ndarray) -> float:
        """Analyze texture to confirm belt material vs gi material"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            
            # Calculate texture features
            # Belts typically have more uniform texture than gis
            
            # Standard deviation (belts are more uniform)
            texture_uniformity = 1.0 - (np.std(gray) / 255.0)
            
            # Edge density (belts have fewer edges)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.count_nonzero(edges) / edges.size
            edge_score = max(0.0, 1.0 - edge_density * 10)
            
            # Horizontal line detection (belts are typically horizontal)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=10, maxLineGap=5)
            horizontal_lines = 0
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                    if angle < 15 or angle > 165:  # Nearly horizontal
                        horizontal_lines += 1
            
            line_score = min(1.0, horizontal_lines / 5.0)  # Normalize to 0-1
            
            # Combine texture features
            texture_score = (texture_uniformity + edge_score + line_score) / 3
            
            return texture_score
            
        except Exception as e:
            self.logger.error(f"Error in belt texture analysis: {e}")
            return 0.5
    
    def _detect_belt_stripes(self, frame: np.ndarray, belt_bbox: Tuple[int, int, int, int]) -> Tuple[BeltStripe, float]:
        """Detect stripes on a belt"""
        try:
            x, y, w, h = belt_bbox
            
            # Extract belt region
            belt_region = frame[y:y+h, x:x+w]
            
            if belt_region.size == 0:
                return BeltStripe.NONE, 0.0
            
            # Convert to grayscale for stripe detection
            gray = cv2.cvtColor(belt_region, cv2.COLOR_BGR2GRAY)
            
            # Apply morphological operations to enhance stripes
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
            enhanced = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
            
            # Threshold to isolate bright stripes
            _, binary = cv2.threshold(enhanced, 30, 255, cv2.THRESH_BINARY)
            
            # Find contours (potential stripes)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours based on stripe characteristics
            valid_stripes = []
            min_stripe_area = (w * h) // 50  # Minimum stripe area
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < min_stripe_area:
                    continue
                
                # Check aspect ratio (stripes are typically wider than tall)
                x_c, y_c, w_c, h_c = cv2.boundingRect(contour)
                aspect_ratio = w_c / h_c if h_c > 0 else 0
                
                if aspect_ratio > 2.0:  # Stripe-like aspect ratio
                    valid_stripes.append(contour)
            
            # Determine stripe count
            stripe_count = min(len(valid_stripes), 4)  # Maximum 4 stripes
            
            # Calculate confidence based on stripe characteristics
            if stripe_count == 0:
                return BeltStripe.NONE, 0.8
            else:
                # Confidence decreases with more stripes (harder to detect accurately)
                confidence = max(0.5, 1.0 - (stripe_count - 1) * 0.1)
                return BeltStripe(stripe_count), confidence
            
        except Exception as e:
            self.logger.error(f"Error detecting belt stripes: {e}")
            return BeltStripe.NONE, 0.0
    
    def _calculate_consistency_score(self, fighter_id: str, current_belt: BeltLevel, current_stripes: BeltStripe) -> float:
        """Calculate consistency score based on detection history"""
        if fighter_id not in self.fighter_profiles:
            return 0.0
        
        profile = self.fighter_profiles[fighter_id]
        history = profile.detection_history[-self.consistency_window:]
        
        if len(history) < 2:
            return 0.0
        
        belt_consistent = sum(1 for _, belt, _, _ in history if belt == current_belt)
        stripe_consistent = sum(1 for _, _, stripes, _ in history if stripes == current_stripes)
        
        belt_consistency = belt_consistent / len(history)
        stripe_consistency = stripe_consistent / len(history)
        
        return (belt_consistency + stripe_consistency) / 2
    
    def _assign_fighter_belts(self, fighter_profiles: List[FighterBeltProfile]) -> Dict[str, Tuple[BeltLevel, BeltStripe]]:
        """Assign belt levels to fighters"""
        assignment = {}
        
        for profile in fighter_profiles:
            assignment[profile.fighter_id] = (profile.belt_level, profile.stripe_count)
        
        return assignment
    
    def _calculate_overall_confidence(self, fighter_profiles: List[FighterBeltProfile]) -> float:
        """Calculate overall confidence score for the detection"""
        if not fighter_profiles:
            return 0.0
        
        total_confidence = sum(profile.confidence * profile.consistency_score 
                              for profile in fighter_profiles)
        max_possible = len(fighter_profiles)
        
        return total_confidence / max_possible if max_possible > 0 else 0.0
    
    def _update_tracking_history(self, fighter_profiles: List[FighterBeltProfile], frame_number: int):
        """Update fighter tracking history"""
        for profile in fighter_profiles:
            self.fighter_profiles[profile.fighter_id] = profile
    
    def get_current_fighter_belts(self) -> Dict[str, Tuple[BeltLevel, BeltStripe]]:
        """Get current fighter belt assignments"""
        with self.processing_lock:
            if not self.detection_history:
                return {}
            
            latest_result = self.detection_history[-1]
            return latest_result.match_belt_assignment.copy()
    
    def get_detection_statistics(self) -> Dict[str, Any]:
        """Get belt detection statistics"""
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
    
    def get_fighter_belt_history(self, fighter_id: str) -> List[Tuple[float, BeltLevel, BeltStripe, float]]:
        """Get belt detection history for a specific fighter"""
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
            if 'belt_region_height_ratio' in params:
                self.belt_region_height_ratio = params['belt_region_height_ratio']
            
            self.logger.info(f"Updated belt detection parameters: {params}")
    
    def get_belt_level_info(self) -> Dict[str, Any]:
        """Get information about belt levels and their requirements"""
        return {
            'belt_levels': [level.value for level in BeltLevel],
            'stripe_counts': [stripe.value for stripe in BeltStripe],
            'ibjjf_belt_system': {
                'adult_belts': ['white', 'blue', 'purple', 'brown', 'black'],
                'master_belts': ['coral', 'red'],
                'stripe_system': {
                    'white_to_brown': 'Up to 4 stripes per belt level',
                    'black': 'Degrees instead of stripes',
                    'coral': '7th and 8th degree',
                    'red': '9th and 10th degree'
                }
            }
        }

# Global detector instance
belt_level_detector = BeltLevelDetector()

def initialize_belt_level_detection() -> BeltLevelDetector:
    """Initialize the belt level detection system"""
    global belt_level_detector
    belt_level_detector = BeltLevelDetector()
    return belt_level_detector