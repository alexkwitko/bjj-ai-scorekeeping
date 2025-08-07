#!/usr/bin/env python3
"""
Fighter Tracking System
Advanced tracking of individual fighters through matches with identity persistence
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
import uuid
from datetime import datetime, timedelta
import mediapipe as mp

class FighterPosition(Enum):
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"
    UNKNOWN = "unknown"

class TrackingState(Enum):
    ACTIVE = "active"
    LOST = "lost"
    RECOVERED = "recovered"
    INACTIVE = "inactive"

@dataclass
class FighterFeatures:
    """Physical and visual features for fighter identification"""
    height_ratio: float  # Height relative to frame
    width_ratio: float   # Width relative to frame
    body_proportions: Dict[str, float]  # Limb ratios, etc.
    gi_color: Optional[str] = None
    belt_color: Optional[str] = None
    dominant_colors: List[Tuple[int, int, int]] = field(default_factory=list)
    pose_landmarks: Optional[List[float]] = None
    movement_signature: List[float] = field(default_factory=list)

@dataclass
class FighterBoundingBox:
    x: int
    y: int
    width: int
    height: int
    confidence: float
    timestamp: float

@dataclass
class FighterTrack:
    """Complete tracking information for a fighter"""
    fighter_id: str
    session_id: str
    position: FighterPosition
    features: FighterFeatures
    bounding_boxes: deque = field(default_factory=lambda: deque(maxlen=50))
    tracking_state: TrackingState = TrackingState.ACTIVE
    last_seen: float = 0.0
    first_detected: float = 0.0
    confidence_score: float = 0.0
    frames_tracked: int = 0
    frames_lost: int = 0
    recovery_attempts: int = 0
    position_history: deque = field(default_factory=lambda: deque(maxlen=100))
    velocity: Tuple[float, float] = (0.0, 0.0)
    predicted_position: Optional[Tuple[int, int, int, int]] = None

@dataclass
class MatchParticipants:
    """Information about fighters in a match"""
    fighter_left: Optional[FighterTrack] = None
    fighter_right: Optional[FighterTrack] = None
    additional_fighters: List[FighterTrack] = field(default_factory=list)
    match_start_time: float = 0.0
    total_fighters_detected: int = 0

class FighterTracker:
    """Advanced fighter tracking system with identity persistence"""
    
    def __init__(self):
        # MediaPipe components
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Tracking parameters
        self.max_tracking_distance = 100  # Maximum pixel distance for same fighter
        self.lost_threshold_frames = 30   # Frames before marking as lost
        self.recovery_threshold_frames = 10  # Frames to attempt recovery
        self.confidence_threshold = 0.7
        
        # Active tracking data
        self.active_tracks = {}  # fighter_id -> FighterTrack
        self.match_participants = MatchParticipants()
        
        # History and statistics
        self.tracking_history = deque(maxlen=1000)
        self.session_id = str(uuid.uuid4())
        
        # Performance metrics
        self.total_detections = 0
        self.successful_tracks = 0
        self.lost_tracks = 0
        self.recovered_tracks = 0
        
        # Feature extraction
        self.feature_extractor = FighterFeatureExtractor()
        self.similarity_calculator = FighterSimilarityCalculator()
        
        # Threading
        self.tracking_lock = threading.RLock()
        self.background_thread = None
        self.running = False
        
        self.logger = logging.getLogger(__name__)
    
    def update_tracking(self, frame: np.ndarray, frame_number: int = 0) -> Dict[str, Any]:
        """Update fighter tracking for current frame"""
        start_time = time.time()
        
        try:
            with self.tracking_lock:
                # Detect fighters in current frame
                detections = self._detect_fighters(frame)
                
                # Match detections with existing tracks
                matched_tracks, new_detections = self._match_detections_to_tracks(detections)
                
                # Update existing tracks
                for track_id, detection in matched_tracks.items():
                    self._update_existing_track(track_id, detection, frame, frame_number)
                
                # Create new tracks for unmatched detections
                for detection in new_detections:
                    self._create_new_track(detection, frame, frame_number)
                
                # Handle lost tracks
                self._handle_lost_tracks(frame_number)
                
                # Update match participants
                self._update_match_participants()
                
                # Clean up inactive tracks
                self._cleanup_inactive_tracks()
                
                processing_time = time.time() - start_time
                
                # Create tracking result
                result = {
                    'timestamp': time.time(),
                    'frame_number': frame_number,
                    'active_fighters': len([t for t in self.active_tracks.values() if t.tracking_state == TrackingState.ACTIVE]),
                    'total_tracked': len(self.active_tracks),
                    'match_participants': self._serialize_match_participants(),
                    'processing_time': processing_time
                }
                
                self.tracking_history.append(result)
                self.total_detections += 1
                
                return result
                
        except Exception as e:
            self.logger.error(f"Error updating fighter tracking: {e}")
            return {
                'timestamp': time.time(),
                'frame_number': frame_number,
                'active_fighters': 0,
                'total_tracked': 0,
                'match_participants': {},
                'processing_time': time.time() - start_time,
                'error': str(e)
            }
    
    def _detect_fighters(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect fighters in the current frame"""
        detections = []
        
        try:
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Use MediaPipe Pose to detect people
            with self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ) as pose:
                results = pose.process(rgb_frame)
                
                if results.pose_landmarks:
                    # Extract bounding box and features
                    bbox = self._extract_bounding_box(results.pose_landmarks, frame.shape)
                    if bbox:
                        features = self.feature_extractor.extract_features(frame, results.pose_landmarks, bbox)
                        
                        detection = {
                            'bounding_box': bbox,
                            'features': features,
                            'landmarks': results.pose_landmarks,
                            'confidence': self._calculate_detection_confidence(results.pose_landmarks),
                            'timestamp': time.time()
                        }
                        detections.append(detection)
            
            # Additional detection using background subtraction or other methods could be added here
            
        except Exception as e:
            self.logger.error(f"Error detecting fighters: {e}")
        
        return detections
    
    def _extract_bounding_box(self, landmarks, frame_shape) -> Optional[Tuple[int, int, int, int]]:
        """Extract bounding box from pose landmarks"""
        try:
            h, w, _ = frame_shape
            
            # Get all visible landmarks
            x_coords = [int(lm.x * w) for lm in landmarks.landmark if lm.visibility > 0.5]
            y_coords = [int(lm.y * h) for lm in landmarks.landmark if lm.visibility > 0.5]
            
            if not x_coords or not y_coords:
                return None
            
            x_min, x_max = max(0, min(x_coords) - 20), min(w, max(x_coords) + 20)
            y_min, y_max = max(0, min(y_coords) - 20), min(h, max(y_coords) + 20)
            
            return (x_min, y_min, x_max - x_min, y_max - y_min)
            
        except Exception as e:
            self.logger.error(f"Error extracting bounding box: {e}")
            return None
    
    def _calculate_detection_confidence(self, landmarks) -> float:
        """Calculate confidence score for detection"""
        try:
            visible_landmarks = [lm for lm in landmarks.landmark if lm.visibility > 0.5]
            total_landmarks = len(landmarks.landmark)
            
            if total_landmarks == 0:
                return 0.0
            
            visibility_score = len(visible_landmarks) / total_landmarks
            
            # Average visibility confidence
            avg_visibility = sum(lm.visibility for lm in visible_landmarks) / len(visible_landmarks) if visible_landmarks else 0
            
            return (visibility_score + avg_visibility) / 2
            
        except Exception:
            return 0.5
    
    def _match_detections_to_tracks(self, detections: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
        """Match detections to existing tracks"""
        matched_tracks = {}
        unmatched_detections = []
        
        # Calculate similarity between detections and existing tracks
        for detection in detections:
            best_match = None
            best_similarity = 0.0
            
            for track_id, track in self.active_tracks.items():
                if track.tracking_state == TrackingState.INACTIVE:
                    continue
                
                similarity = self.similarity_calculator.calculate_similarity(detection, track)
                
                # Check spatial distance
                if track.bounding_boxes:
                    last_bbox = track.bounding_boxes[-1]
                    current_bbox = detection['bounding_box']
                    distance = self._calculate_bbox_distance(last_bbox, current_bbox)
                    
                    if distance > self.max_tracking_distance:
                        continue
                
                if similarity > best_similarity and similarity > self.confidence_threshold:
                    best_similarity = similarity
                    best_match = track_id
            
            if best_match:
                matched_tracks[best_match] = detection
            else:
                unmatched_detections.append(detection)
        
        return matched_tracks, unmatched_detections
    
    def _calculate_bbox_distance(self, bbox1: FighterBoundingBox, bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate distance between two bounding boxes"""
        x1, y1 = bbox1.x + bbox1.width // 2, bbox1.y + bbox1.height // 2
        x2, y2 = bbox2[0] + bbox2[2] // 2, bbox2[1] + bbox2[3] // 2
        
        return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    
    def _update_existing_track(self, track_id: str, detection: Dict[str, Any], frame: np.ndarray, frame_number: int):
        """Update an existing fighter track"""
        track = self.active_tracks[track_id]
        
        # Update bounding box
        bbox = detection['bounding_box']
        track.bounding_boxes.append(FighterBoundingBox(
            x=bbox[0], y=bbox[1], width=bbox[2], height=bbox[3],
            confidence=detection['confidence'],
            timestamp=detection['timestamp']
        ))
        
        # Update features
        track.features = self.feature_extractor.update_features(track.features, detection['features'])
        
        # Update tracking state
        if track.tracking_state == TrackingState.LOST:
            track.tracking_state = TrackingState.RECOVERED
            track.recovery_attempts += 1
            self.recovered_tracks += 1
        else:
            track.tracking_state = TrackingState.ACTIVE
        
        # Update position history
        center_x = bbox[0] + bbox[2] // 2
        center_y = bbox[1] + bbox[3] // 2
        track.position_history.append((center_x, center_y, detection['timestamp']))
        
        # Calculate velocity
        if len(track.position_history) >= 2:
            prev_pos = track.position_history[-2]
            curr_pos = track.position_history[-1]
            dt = curr_pos[2] - prev_pos[2]
            if dt > 0:
                vx = (curr_pos[0] - prev_pos[0]) / dt
                vy = (curr_pos[1] - prev_pos[1]) / dt
                track.velocity = (vx, vy)
        
        # Update timestamps and counters
        track.last_seen = detection['timestamp']
        track.frames_tracked += 1
        track.frames_lost = 0
        track.confidence_score = detection['confidence']
    
    def _create_new_track(self, detection: Dict[str, Any], frame: np.ndarray, frame_number: int):
        """Create a new fighter track"""
        fighter_id = f"fighter_{int(time.time() * 1000)}_{frame_number}"
        
        # Determine position (left/right/center)
        bbox = detection['bounding_box']
        frame_width = frame.shape[1]
        center_x = bbox[0] + bbox[2] // 2
        
        if center_x < frame_width // 3:
            position = FighterPosition.LEFT
        elif center_x > 2 * frame_width // 3:
            position = FighterPosition.RIGHT
        else:
            position = FighterPosition.CENTER
        
        # Create new track
        track = FighterTrack(
            fighter_id=fighter_id,
            session_id=self.session_id,
            position=position,
            features=detection['features'],
            tracking_state=TrackingState.ACTIVE,
            last_seen=detection['timestamp'],
            first_detected=detection['timestamp'],
            confidence_score=detection['confidence'],
            frames_tracked=1
        )
        
        # Add initial bounding box
        track.bounding_boxes.append(FighterBoundingBox(
            x=bbox[0], y=bbox[1], width=bbox[2], height=bbox[3],
            confidence=detection['confidence'],
            timestamp=detection['timestamp']
        ))
        
        # Add initial position
        center_x = bbox[0] + bbox[2] // 2
        center_y = bbox[1] + bbox[3] // 2
        track.position_history.append((center_x, center_y, detection['timestamp']))
        
        self.active_tracks[fighter_id] = track
        self.successful_tracks += 1
        
        self.logger.info(f"Created new fighter track: {fighter_id} at position {position.value}")
    
    def _handle_lost_tracks(self, frame_number: int):
        """Handle tracks that have been lost"""
        current_time = time.time()
        
        for track_id, track in list(self.active_tracks.items()):
            time_since_seen = current_time - track.last_seen
            
            if track.tracking_state == TrackingState.ACTIVE and time_since_seen > 1.0:  # 1 second
                track.tracking_state = TrackingState.LOST
                track.frames_lost += 1
                self.lost_tracks += 1
                
            elif track.tracking_state == TrackingState.LOST:
                track.frames_lost += 1
                
                # Try to predict position for recovery
                if track.velocity != (0.0, 0.0) and track.position_history:
                    last_pos = track.position_history[-1]
                    dt = time_since_seen
                    pred_x = int(last_pos[0] + track.velocity[0] * dt)
                    pred_y = int(last_pos[1] + track.velocity[1] * dt)
                    
                    # Create predicted bounding box
                    if track.bounding_boxes:
                        last_bbox = track.bounding_boxes[-1]
                        track.predicted_position = (
                            pred_x - last_bbox.width // 2,
                            pred_y - last_bbox.height // 2,
                            last_bbox.width,
                            last_bbox.height
                        )
                
                # Mark as inactive if lost for too long
                if track.frames_lost > self.lost_threshold_frames:
                    track.tracking_state = TrackingState.INACTIVE
    
    def _update_match_participants(self):
        """Update match participants based on current tracks"""
        active_tracks = [t for t in self.active_tracks.values() 
                        if t.tracking_state in [TrackingState.ACTIVE, TrackingState.RECOVERED]]
        
        # Sort by position
        left_fighters = [t for t in active_tracks if t.position == FighterPosition.LEFT]
        right_fighters = [t for t in active_tracks if t.position == FighterPosition.RIGHT]
        center_fighters = [t for t in active_tracks if t.position == FighterPosition.CENTER]
        
        # Assign primary fighters
        if left_fighters:
            # Choose most confident left fighter
            self.match_participants.fighter_left = max(left_fighters, key=lambda x: x.confidence_score)
        
        if right_fighters:
            # Choose most confident right fighter
            self.match_participants.fighter_right = max(right_fighters, key=lambda x: x.confidence_score)
        
        # Additional fighters (referees, coaches, etc.)
        additional = center_fighters.copy()
        if left_fighters and self.match_participants.fighter_left:
            additional.extend([f for f in left_fighters if f != self.match_participants.fighter_left])
        if right_fighters and self.match_participants.fighter_right:
            additional.extend([f for f in right_fighters if f != self.match_participants.fighter_right])
        
        self.match_participants.additional_fighters = additional
        self.match_participants.total_fighters_detected = len(active_tracks)
    
    def _cleanup_inactive_tracks(self):
        """Remove old inactive tracks"""
        current_time = time.time()
        inactive_threshold = 300  # 5 minutes
        
        to_remove = []
        for track_id, track in self.active_tracks.items():
            if (track.tracking_state == TrackingState.INACTIVE and 
                current_time - track.last_seen > inactive_threshold):
                to_remove.append(track_id)
        
        for track_id in to_remove:
            del self.active_tracks[track_id]
    
    def _serialize_match_participants(self) -> Dict[str, Any]:
        """Serialize match participants for JSON response"""
        result = {
            'fighter_left': None,
            'fighter_right': None,
            'additional_fighters': [],
            'total_fighters_detected': self.match_participants.total_fighters_detected
        }
        
        if self.match_participants.fighter_left:
            result['fighter_left'] = self._serialize_fighter_track(self.match_participants.fighter_left)
        
        if self.match_participants.fighter_right:
            result['fighter_right'] = self._serialize_fighter_track(self.match_participants.fighter_right)
        
        result['additional_fighters'] = [
            self._serialize_fighter_track(fighter) 
            for fighter in self.match_participants.additional_fighters
        ]
        
        return result
    
    def _serialize_fighter_track(self, track: FighterTrack) -> Dict[str, Any]:
        """Serialize a fighter track for JSON response"""
        current_bbox = track.bounding_boxes[-1] if track.bounding_boxes else None
        
        return {
            'fighter_id': track.fighter_id,
            'position': track.position.value,
            'tracking_state': track.tracking_state.value,
            'confidence_score': track.confidence_score,
            'frames_tracked': track.frames_tracked,
            'frames_lost': track.frames_lost,
            'gi_color': track.features.gi_color,
            'belt_color': track.features.belt_color,
            'current_bounding_box': {
                'x': current_bbox.x,
                'y': current_bbox.y,
                'width': current_bbox.width,
                'height': current_bbox.height,
                'confidence': current_bbox.confidence
            } if current_bbox else None,
            'velocity': track.velocity,
            'predicted_position': track.predicted_position
        }
    
    def get_fighter_by_id(self, fighter_id: str) -> Optional[FighterTrack]:
        """Get a specific fighter track by ID"""
        return self.active_tracks.get(fighter_id)
    
    def get_match_participants(self) -> MatchParticipants:
        """Get current match participants"""
        return self.match_participants
    
    def get_tracking_statistics(self) -> Dict[str, Any]:
        """Get tracking system statistics"""
        with self.tracking_lock:
            active_count = len([t for t in self.active_tracks.values() if t.tracking_state == TrackingState.ACTIVE])
            lost_count = len([t for t in self.active_tracks.values() if t.tracking_state == TrackingState.LOST])
            
            return {
                'total_detections': self.total_detections,
                'successful_tracks': self.successful_tracks,
                'lost_tracks': self.lost_tracks,
                'recovered_tracks': self.recovered_tracks,
                'active_tracks': active_count,
                'lost_tracks_current': lost_count,
                'total_tracked_fighters': len(self.active_tracks),
                'session_id': self.session_id
            }
    
    def reset_tracking(self):
        """Reset all tracking data"""
        with self.tracking_lock:
            self.active_tracks.clear()
            self.match_participants = MatchParticipants()
            self.session_id = str(uuid.uuid4())
            self.total_detections = 0
            self.successful_tracks = 0
            self.lost_tracks = 0
            self.recovered_tracks = 0
            
            self.logger.info("Fighter tracking reset")


class FighterFeatureExtractor:
    """Extract visual and physical features from fighters"""
    
    def extract_features(self, frame: np.ndarray, landmarks, bbox: Tuple[int, int, int, int]) -> FighterFeatures:
        """Extract features from a detected fighter"""
        try:
            h, w = frame.shape[:2]
            x, y, width, height = bbox
            
            # Extract region
            fighter_region = frame[y:y+height, x:x+width] if y+height <= h and x+width <= w else frame
            
            # Basic proportions
            height_ratio = height / h
            width_ratio = width / w
            
            # Body proportions from landmarks
            body_proportions = self._calculate_body_proportions(landmarks, frame.shape)
            
            # Dominant colors
            dominant_colors = self._extract_dominant_colors(fighter_region)
            
            # Movement signature (placeholder for now)
            movement_signature = []
            
            # Pose landmarks as feature vector
            pose_landmarks = self._landmarks_to_vector(landmarks) if landmarks else None
            
            return FighterFeatures(
                height_ratio=height_ratio,
                width_ratio=width_ratio,
                body_proportions=body_proportions,
                dominant_colors=dominant_colors,
                pose_landmarks=pose_landmarks,
                movement_signature=movement_signature
            )
            
        except Exception as e:
            logging.getLogger(__name__).error(f"Error extracting features: {e}")
            return FighterFeatures(height_ratio=0.0, width_ratio=0.0, body_proportions={})
    
    def update_features(self, old_features: FighterFeatures, new_features: FighterFeatures) -> FighterFeatures:
        """Update features with temporal smoothing"""
        # Simple averaging for now - could be more sophisticated
        alpha = 0.7  # Weight for new features
        
        updated_features = FighterFeatures(
            height_ratio=alpha * new_features.height_ratio + (1 - alpha) * old_features.height_ratio,
            width_ratio=alpha * new_features.width_ratio + (1 - alpha) * old_features.width_ratio,
            body_proportions=new_features.body_proportions,  # Use latest
            gi_color=new_features.gi_color or old_features.gi_color,
            belt_color=new_features.belt_color or old_features.belt_color,
            dominant_colors=new_features.dominant_colors,
            pose_landmarks=new_features.pose_landmarks,
            movement_signature=old_features.movement_signature + new_features.movement_signature
        )
        
        # Keep movement signature bounded
        if len(updated_features.movement_signature) > 20:
            updated_features.movement_signature = updated_features.movement_signature[-20:]
        
        return updated_features
    
    def _calculate_body_proportions(self, landmarks, frame_shape) -> Dict[str, float]:
        """Calculate body proportion ratios"""
        try:
            if not landmarks:
                return {}
            
            h, w = frame_shape[:2]
            proportions = {}
            
            # Get key landmarks
            left_shoulder = landmarks.landmark[11]
            right_shoulder = landmarks.landmark[12]
            left_hip = landmarks.landmark[23]
            right_hip = landmarks.landmark[24]
            left_knee = landmarks.landmark[25]
            right_knee = landmarks.landmark[26]
            
            # Calculate torso height
            shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
            hip_y = (left_hip.y + right_hip.y) / 2
            proportions['torso_height'] = abs(hip_y - shoulder_y)
            
            # Calculate shoulder width
            proportions['shoulder_width'] = abs(right_shoulder.x - left_shoulder.x)
            
            # Calculate leg length
            knee_y = (left_knee.y + right_knee.y) / 2
            proportions['leg_length'] = abs(knee_y - hip_y)
            
            return proportions
            
        except Exception:
            return {}
    
    def _extract_dominant_colors(self, region: np.ndarray, k: int = 3) -> List[Tuple[int, int, int]]:
        """Extract dominant colors from fighter region"""
        try:
            if region.size == 0:
                return []
            
            # Reshape for clustering
            data = region.reshape((-1, 3))
            
            # Sample if too large
            if len(data) > 1000:
                indices = np.random.choice(len(data), 1000, replace=False)
                data = data[indices]
            
            # K-means clustering
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=min(k, len(data)), random_state=42)
            kmeans.fit(data)
            
            # Get dominant colors
            colors = kmeans.cluster_centers_.astype(int)
            return [tuple(color) for color in colors]
            
        except Exception:
            return []
    
    def _landmarks_to_vector(self, landmarks) -> List[float]:
        """Convert pose landmarks to feature vector"""
        try:
            vector = []
            for landmark in landmarks.landmark:
                vector.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
            return vector
        except Exception:
            return []


class FighterSimilarityCalculator:
    """Calculate similarity between fighters for tracking"""
    
    def calculate_similarity(self, detection: Dict[str, Any], track: FighterTrack) -> float:
        """Calculate similarity score between detection and track"""
        try:
            detection_features = detection['features']
            track_features = track.features
            
            similarities = []
            
            # Size similarity
            size_sim = self._calculate_size_similarity(detection_features, track_features)
            similarities.append(size_sim * 0.3)
            
            # Color similarity
            color_sim = self._calculate_color_similarity(detection_features, track_features)
            similarities.append(color_sim * 0.3)
            
            # Pose similarity
            pose_sim = self._calculate_pose_similarity(detection_features, track_features)
            similarities.append(pose_sim * 0.2)
            
            # Position similarity
            pos_sim = self._calculate_position_similarity(detection, track)
            similarities.append(pos_sim * 0.2)
            
            return sum(similarities)
            
        except Exception as e:
            logging.getLogger(__name__).error(f"Error calculating similarity: {e}")
            return 0.0
    
    def _calculate_size_similarity(self, feat1: FighterFeatures, feat2: FighterFeatures) -> float:
        """Calculate size-based similarity"""
        try:
            height_diff = abs(feat1.height_ratio - feat2.height_ratio)
            width_diff = abs(feat1.width_ratio - feat2.width_ratio)
            
            # Convert differences to similarity (0-1)
            height_sim = max(0, 1 - height_diff * 5)  # Scale factor
            width_sim = max(0, 1 - width_diff * 5)
            
            return (height_sim + width_sim) / 2
        except Exception:
            return 0.5
    
    def _calculate_color_similarity(self, feat1: FighterFeatures, feat2: FighterFeatures) -> float:
        """Calculate color-based similarity"""
        try:
            if not feat1.dominant_colors or not feat2.dominant_colors:
                return 0.5
            
            # Compare dominant colors
            similarities = []
            for color1 in feat1.dominant_colors:
                best_match = 0.0
                for color2 in feat2.dominant_colors:
                    # Euclidean distance in RGB space
                    distance = np.sqrt(sum((c1 - c2) ** 2 for c1, c2 in zip(color1, color2)))
                    similarity = max(0, 1 - distance / 441.67)  # Max distance is sqrt(3 * 255^2)
                    best_match = max(best_match, similarity)
                similarities.append(best_match)
            
            return sum(similarities) / len(similarities) if similarities else 0.5
        except Exception:
            return 0.5
    
    def _calculate_pose_similarity(self, feat1: FighterFeatures, feat2: FighterFeatures) -> float:
        """Calculate pose-based similarity"""
        try:
            if not feat1.pose_landmarks or not feat2.pose_landmarks:
                return 0.5
            
            # Simple cosine similarity
            vec1 = np.array(feat1.pose_landmarks)
            vec2 = np.array(feat2.pose_landmarks)
            
            if len(vec1) != len(vec2):
                return 0.5
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.5
            
            similarity = dot_product / (norm1 * norm2)
            return max(0, similarity)
        except Exception:
            return 0.5
    
    def _calculate_position_similarity(self, detection: Dict[str, Any], track: FighterTrack) -> float:
        """Calculate position-based similarity"""
        try:
            if not track.bounding_boxes:
                return 0.5
            
            current_bbox = detection['bounding_box']
            last_bbox = track.bounding_boxes[-1]
            
            # Center positions
            curr_center = (current_bbox[0] + current_bbox[2] // 2, current_bbox[1] + current_bbox[3] // 2)
            last_center = (last_bbox.x + last_bbox.width // 2, last_bbox.y + last_bbox.height // 2)
            
            # Distance
            distance = np.sqrt((curr_center[0] - last_center[0]) ** 2 + (curr_center[1] - last_center[1]) ** 2)
            
            # Convert to similarity (closer = more similar)
            max_distance = 200  # Pixels
            similarity = max(0, 1 - distance / max_distance)
            
            return similarity
        except Exception:
            return 0.5


# Global tracker instance
fighter_tracker = FighterTracker()

def initialize_fighter_tracking() -> FighterTracker:
    """Initialize the fighter tracking system"""
    global fighter_tracker
    fighter_tracker = FighterTracker()
    return fighter_tracker