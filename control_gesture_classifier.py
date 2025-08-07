"""
Control Gesture Classifier for BJJ AI Scorekeeping
ML-based classification for referee control gestures (non-scoring)
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler, LabelEncoder
import mediapipe as mp
import time
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import json
import pickle
from pathlib import Path

class ControlGesture(Enum):
    """IBJJF referee control gestures"""
    ADVANTAGE = "advantage"           # Arm extended to side, palm down
    STOP_PAUSE = "stop_pause"        # Both arms up, palms down ("Parou")
    START_RESUME = "start_resume"    # Verbal + gesture ("Combate")
    WINNER_DECLARATION = "winner"    # Raising winner's arm
    DISQUALIFICATION = "disqualification"  # Arms crossed in X
    GI_ADJUSTMENT = "gi_adjustment"  # Arms crossed downward at waist
    BELT_ADJUSTMENT = "belt_adjustment"  # Hands at waist, fists clenched
    BOUNDARY_WARNING = "boundary"    # Open palm, circular motion
    STALLING_WARNING = "stalling"    # Pointing at athlete
    NO_GESTURE = "no_gesture"        # No control gesture detected

@dataclass
class GestureFeatures:
    """Feature vector for gesture classification"""
    pose_landmarks: np.ndarray      # 33 pose landmarks * 4 (x,y,z,visibility) = 132 features
    hand_landmarks: np.ndarray      # Up to 2 hands * 21 landmarks * 3 (x,y,z) = 126 features  
    gesture_dynamics: np.ndarray    # Temporal features (velocity, acceleration) = 20 features
    spatial_features: np.ndarray    # Spatial relationships = 30 features
    
class ControlGestureClassifier:
    """
    ML classifier for referee control gestures
    """
    
    def __init__(self, model_dir: str = "models/control_gestures"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize MediaPipe
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        
        try:
            self.pose_detector = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.6
            )
            
            self.hands_detector = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.6
            )
            
            self.mediapipe_available = True
            
        except Exception as e:
            logging.error(f"MediaPipe initialization failed: {e}")
            self.mediapipe_available = False
        
        # Model components
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Feature extraction
        self.feature_dim = 308  # 132 + 126 + 20 + 30
        self.pose_history = []
        self.hand_history = []
        self.max_history_length = 10  # For temporal features
        
        # Load existing model if available
        self.load_model()
        
        # Performance tracking
        self.prediction_count = 0
        self.processing_times = []
        
        # Configure logger properly
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def extract_features(self, frame: np.ndarray) -> Optional[GestureFeatures]:
        """Extract features from frame for gesture classification"""
        if not self.mediapipe_available:
            return None
        
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Get pose landmarks
            pose_results = self.pose_detector.process(rgb_frame)
            hands_results = self.hands_detector.process(rgb_frame)
            
            # Extract pose features
            pose_features = self._extract_pose_features(pose_results, frame.shape)
            
            # Extract hand features  
            hand_features = self._extract_hand_features(hands_results, frame.shape)
            
            # Update history for temporal features
            self.pose_history.append(pose_features)
            self.hand_history.append(hand_features)
            
            if len(self.pose_history) > self.max_history_length:
                self.pose_history.pop(0)
                self.hand_history.pop(0)
            
            # Extract temporal dynamics
            dynamics_features = self._extract_dynamics_features()
            
            # Extract spatial relationships
            spatial_features = self._extract_spatial_features(pose_results, hands_results, frame.shape)
            
            return GestureFeatures(
                pose_landmarks=pose_features,
                hand_landmarks=hand_features,
                gesture_dynamics=dynamics_features,
                spatial_features=spatial_features
            )
            
        except Exception as e:
            self.logger.error(f"Feature extraction error: {e}")
            return None
    
    def _extract_pose_features(self, pose_results, frame_shape) -> np.ndarray:
        """Extract pose landmark features"""
        features = np.zeros(132)  # 33 landmarks * 4 values
        
        if pose_results.pose_landmarks:
            landmarks = pose_results.pose_landmarks.landmark
            h, w = frame_shape[:2]
            
            for i, landmark in enumerate(landmarks):
                base_idx = i * 4
                # Normalize coordinates to frame size
                features[base_idx] = landmark.x
                features[base_idx + 1] = landmark.y  
                features[base_idx + 2] = landmark.z
                features[base_idx + 3] = landmark.visibility if hasattr(landmark, 'visibility') else 1.0
        
        return features
    
    def _extract_hand_features(self, hands_results, frame_shape) -> np.ndarray:
        """Extract hand landmark features"""
        features = np.zeros(126)  # 2 hands * 21 landmarks * 3 values
        
        if hands_results.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(hands_results.multi_hand_landmarks):
                if hand_idx >= 2:  # Only process first 2 hands
                    break
                    
                landmarks = hand_landmarks.landmark
                h, w = frame_shape[:2]
                
                for lm_idx, landmark in enumerate(landmarks):
                    base_idx = (hand_idx * 21 + lm_idx) * 3
                    features[base_idx] = landmark.x
                    features[base_idx + 1] = landmark.y
                    features[base_idx + 2] = landmark.z
        
        return features
    
    def _extract_dynamics_features(self) -> np.ndarray:
        """Extract temporal dynamics features"""
        features = np.zeros(20)
        
        if len(self.pose_history) >= 2:
            try:
                # Calculate velocities and accelerations for key landmarks
                current_pose = self.pose_history[-1]
                prev_pose = self.pose_history[-2]
                
                # Wrist velocities (both hands)
                wrist_indices = [15*4, 16*4]  # Left and right wrist indices in pose features
                for i, wrist_idx in enumerate(wrist_indices):
                    if wrist_idx < len(current_pose):
                        # X and Y velocity
                        features[i*4] = current_pose[wrist_idx] - prev_pose[wrist_idx]
                        features[i*4 + 1] = current_pose[wrist_idx + 1] - prev_pose[wrist_idx + 1]
                        
                        # Overall movement magnitude
                        features[i*4 + 2] = np.sqrt(features[i*4]**2 + features[i*4 + 1]**2)
                        
                        # Z-axis movement (depth)
                        features[i*4 + 3] = current_pose[wrist_idx + 2] - prev_pose[wrist_idx + 2]
                
                # Shoulder movements (stability indicator)
                shoulder_indices = [11*4, 12*4]  # Left and right shoulder
                for i, shoulder_idx in enumerate(shoulder_indices):
                    if shoulder_idx < len(current_pose):
                        shoulder_movement = np.sqrt(
                            (current_pose[shoulder_idx] - prev_pose[shoulder_idx])**2 +
                            (current_pose[shoulder_idx + 1] - prev_pose[shoulder_idx + 1])**2
                        )
                        features[8 + i] = shoulder_movement
                
                # Overall pose stability
                pose_diff = current_pose - prev_pose
                features[10] = np.mean(np.abs(pose_diff))
                features[11] = np.std(pose_diff)
                
            except Exception as e:
                self.logger.error(f"Dynamics feature extraction error: {e}")
        
        return features
    
    def _extract_spatial_features(self, pose_results, hands_results, frame_shape) -> np.ndarray:
        """Extract spatial relationship features"""
        features = np.zeros(30)
        
        if not pose_results.pose_landmarks:
            return features
        
        try:
            landmarks = pose_results.pose_landmarks.landmark
            h, w = frame_shape[:2]
            
            # Key landmarks
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
            
            # Arm positions relative to body
            features[0] = left_wrist.y - left_shoulder.y  # Left arm height
            features[1] = right_wrist.y - right_shoulder.y  # Right arm height
            
            # Arm extensions (distance from shoulder)
            features[2] = abs(left_wrist.x - left_shoulder.x)  # Left arm extension
            features[3] = abs(right_wrist.x - right_shoulder.x)  # Right arm extension
            
            # Arm angles
            left_arm_angle = self._calculate_arm_angle(left_shoulder, left_wrist)
            right_arm_angle = self._calculate_arm_angle(right_shoulder, right_wrist)
            features[4] = left_arm_angle
            features[5] = right_arm_angle
            
            # Arm symmetry
            features[6] = abs(left_arm_angle - right_arm_angle)
            features[7] = abs(features[0] - features[1])  # Height symmetry
            
            # Hand positions relative to center line (nose)
            features[8] = left_wrist.x - nose.x
            features[9] = right_wrist.x - nose.x
            
            # Both arms up detection (for stop/pause gesture)
            arms_up_threshold = -0.1  # Arms above shoulders
            features[10] = 1.0 if (features[0] < arms_up_threshold and features[1] < arms_up_threshold) else 0.0
            
            # Arms crossed detection (for disqualification)
            arms_crossed = (left_wrist.x > nose.x and right_wrist.x < nose.x) or \
                          (left_wrist.x < nose.x and right_wrist.x > nose.x)
            features[11] = 1.0 if arms_crossed else 0.0
            
            # Single arm extended (for advantage)
            left_extended = features[2] > 0.2  # Significant extension
            right_extended = features[3] > 0.2
            single_arm_extended = (left_extended and not right_extended) or \
                                (right_extended and not left_extended)
            features[12] = 1.0 if single_arm_extended else 0.0
            
            # Hand palm orientations (if hand landmarks available)
            if hands_results.multi_hand_landmarks:
                for hand_idx, hand_landmarks in enumerate(hands_results.multi_hand_landmarks):
                    if hand_idx >= 2:
                        break
                    
                    # Calculate palm normal vector
                    palm_orientation = self._calculate_palm_orientation(hand_landmarks)
                    features[13 + hand_idx * 3:16 + hand_idx * 3] = palm_orientation
            
            # Distance between hands
            features[19] = np.sqrt((left_wrist.x - right_wrist.x)**2 + (left_wrist.y - right_wrist.y)**2)
            
            # Wrist heights relative to different body parts
            features[20] = left_wrist.y - nose.y   # Left wrist to head
            features[21] = right_wrist.y - nose.y  # Right wrist to head
            
            # Arms at waist level (for gi/belt adjustment)
            waist_y = (left_shoulder.y + landmarks[self.mp_pose.PoseLandmark.LEFT_HIP].y) / 2
            features[22] = abs(left_wrist.y - waist_y)
            features[23] = abs(right_wrist.y - waist_y)
            
        except Exception as e:
            self.logger.error(f"Spatial features extraction error: {e}")
        
        return features
    
    def _calculate_arm_angle(self, shoulder, wrist) -> float:
        """Calculate arm angle relative to horizontal"""
        try:
            dx = wrist.x - shoulder.x
            dy = wrist.y - shoulder.y
            angle = np.arctan2(dy, dx)
            return np.degrees(angle)
        except:
            return 0.0
    
    def _calculate_palm_orientation(self, hand_landmarks) -> np.ndarray:
        """Calculate palm normal vector"""
        try:
            landmarks = hand_landmarks.landmark
            
            # Get three points on palm
            wrist = landmarks[0]
            middle_mcp = landmarks[9]  # Middle finger base
            thumb_cmc = landmarks[1]   # Thumb base
            
            # Calculate two vectors on palm plane
            v1 = np.array([middle_mcp.x - wrist.x, middle_mcp.y - wrist.y, middle_mcp.z - wrist.z])
            v2 = np.array([thumb_cmc.x - wrist.x, thumb_cmc.y - wrist.y, thumb_cmc.z - wrist.z])
            
            # Cross product gives normal vector
            normal = np.cross(v1, v2)
            
            # Normalize
            norm = np.linalg.norm(normal)
            if norm > 0:
                normal = normal / norm
                
            return normal
            
        except:
            return np.zeros(3)
    
    def predict(self, frame: np.ndarray) -> Dict[str, Any]:
        """Predict control gesture from frame"""
        start_time = time.time()
        
        if not self.mediapipe_available or self.model is None:
            return {
                'gesture': ControlGesture.NO_GESTURE,
                'confidence': 0.0,
                'error': 'Model or MediaPipe not available'
            }
        
        try:
            # Extract features
            gesture_features = self.extract_features(frame)
            if gesture_features is None:
                return {
                    'gesture': ControlGesture.NO_GESTURE,
                    'confidence': 0.0,
                    'error': 'Feature extraction failed'
                }
            
            # Combine all features
            feature_vector = np.concatenate([
                gesture_features.pose_landmarks,
                gesture_features.hand_landmarks,
                gesture_features.gesture_dynamics,
                gesture_features.spatial_features
            ])
            
            # Scale features
            feature_vector = self.scaler.transform(feature_vector.reshape(1, -1))
            
            # Make prediction
            predictions = self.model.predict(feature_vector, verbose=0)[0]
            predicted_class = np.argmax(predictions)
            confidence = np.max(predictions)
            
            # Convert to gesture enum
            gesture_name = self.label_encoder.inverse_transform([predicted_class])[0]
            gesture = ControlGesture(gesture_name)
            
            # Track performance
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            if len(self.processing_times) > 100:
                self.processing_times.pop(0)
            
            self.prediction_count += 1
            
            return {
                'gesture': gesture,
                'confidence': float(confidence),
                'processing_time': processing_time,
                'feature_quality': self._assess_feature_quality(gesture_features),
                'all_predictions': {
                    self.label_encoder.inverse_transform([i])[0]: float(predictions[i])
                    for i in range(len(predictions))
                }
            }
            
        except Exception as e:
            self.logger.error(f"Prediction error: {e}")
            return {
                'gesture': ControlGesture.NO_GESTURE,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _assess_feature_quality(self, features: GestureFeatures) -> float:
        """Assess quality of extracted features"""
        try:
            quality_score = 0.0
            
            # Check pose landmark visibility
            pose_visibility = features.pose_landmarks[3::4]  # Every 4th element is visibility
            pose_quality = np.mean(pose_visibility[pose_visibility > 0])
            quality_score += pose_quality * 0.4
            
            # Check hand landmark presence
            hand_quality = 1.0 if np.any(features.hand_landmarks != 0) else 0.0
            quality_score += hand_quality * 0.3
            
            # Check temporal consistency
            temporal_quality = 1.0 if len(self.pose_history) >= 3 else len(self.pose_history) / 3.0
            quality_score += temporal_quality * 0.2
            
            # Check spatial feature completeness
            spatial_quality = 1.0 - (np.sum(features.spatial_features == 0) / len(features.spatial_features))
            quality_score += spatial_quality * 0.1
            
            return min(quality_score, 1.0)
            
        except:
            return 0.5
    
    def create_model(self, num_classes: int = 10) -> keras.Model:
        """Create neural network model for control gesture classification"""
        model = keras.Sequential([
            keras.layers.Dense(512, activation='relu', input_shape=(self.feature_dim,)),
            keras.layers.Dropout(0.3),
            keras.layers.BatchNormalization(),
            
            keras.layers.Dense(256, activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.BatchNormalization(),
            
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.2),
            
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.1),
            
            keras.layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, training_data: List[Tuple[np.ndarray, str]], 
                   validation_split: float = 0.2) -> Dict[str, Any]:
        """Train the control gesture classification model"""
        if not training_data:
            return {'success': False, 'error': 'No training data provided'}
        
        try:
            # Prepare data
            X = np.array([sample[0] for sample in training_data])
            y_labels = [sample[1] for sample in training_data]
            
            # Fit label encoder
            self.label_encoder.fit(y_labels)
            y = self.label_encoder.transform(y_labels)
            
            # Scale features
            X = self.scaler.fit_transform(X)
            
            # Create model
            num_classes = len(self.label_encoder.classes_)
            self.model = self.create_model(num_classes)
            
            # Train model
            history = self.model.fit(
                X, y,
                validation_split=validation_split,
                epochs=100,
                batch_size=32,
                verbose=1,
                callbacks=[
                    keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
                    keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5)
                ]
            )
            
            # Save model
            self.save_model()
            
            # Get final metrics
            final_accuracy = max(history.history['val_accuracy'])
            final_loss = min(history.history['val_loss'])
            
            return {
                'success': True,
                'final_accuracy': final_accuracy,
                'final_loss': final_loss,
                'num_classes': num_classes,
                'training_samples': len(training_data)
            }
            
        except Exception as e:
            self.logger.error(f"Model training error: {e}")
            return {'success': False, 'error': str(e)}
    
    def save_model(self):
        """Save model and preprocessing components"""
        try:
            # Save Keras model
            self.model.save(self.model_dir / "control_gesture_model.h5")
            
            # Save preprocessors
            with open(self.model_dir / "scaler.pkl", 'wb') as f:
                pickle.dump(self.scaler, f)
            
            with open(self.model_dir / "label_encoder.pkl", 'wb') as f:
                pickle.dump(self.label_encoder, f)
            
            # Save metadata
            metadata = {
                'feature_dim': self.feature_dim,
                'classes': list(self.label_encoder.classes_) if hasattr(self.label_encoder, 'classes_') else [],
                'created_at': datetime.now().isoformat()
            }
            
            with open(self.model_dir / "metadata.json", 'w') as f:
                json.dump(metadata, f, indent=2)
            
            self.logger.info("Model saved successfully")
            
        except Exception as e:
            self.logger.error(f"Model saving error: {e}")
    
    def load_model(self) -> bool:
        """Load model and preprocessing components"""
        try:
            model_path = self.model_dir / "control_gesture_model.h5"
            scaler_path = self.model_dir / "scaler.pkl"
            encoder_path = self.model_dir / "label_encoder.pkl"
            
            if not all(p.exists() for p in [model_path, scaler_path, encoder_path]):
                self.logger.info("No existing model found")
                return False
            
            # Load model
            self.model = keras.models.load_model(model_path)
            
            # Load preprocessors
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            
            with open(encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            self.logger.info("Model loaded successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Model loading error: {e}")
            return False
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0.0
        
        return {
            'predictions_made': self.prediction_count,
            'avg_processing_time_ms': avg_processing_time * 1000,
            'fps_estimate': 1.0 / avg_processing_time if avg_processing_time > 0 else 0.0,
            'model_loaded': self.model is not None,
            'mediapipe_available': self.mediapipe_available,
            'supported_gestures': [gesture.value for gesture in ControlGesture]
        }


# Global instance
control_gesture_classifier = None

def initialize_control_gesture_classifier(model_dir: str = "models/control_gestures"):
    """Initialize the global control gesture classifier"""
    global control_gesture_classifier
    control_gesture_classifier = ControlGestureClassifier(model_dir)
    return control_gesture_classifier