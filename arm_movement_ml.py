#!/usr/bin/env python3
"""
Arm Movement Machine Learning System for BJJ Referee Detection
Uses MediaPipe pose landmarks to train ML models for arm movement recognition
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import mediapipe as mp
import json
import pickle
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class ArmMovementMLSystem:
    def __init__(self):
        self.model_folder = 'gesture_data/arm_models'
        self.data_folder = 'gesture_data/arm_data'
        self.pose_model_path = os.path.join(self.model_folder, 'arm_pose_model.h5')
        self.rf_model_path = os.path.join(self.model_folder, 'arm_rf_model.pkl')
        self.scaler_path = os.path.join(self.model_folder, 'arm_scaler.pkl')
        self.config_path = os.path.join(self.model_folder, 'arm_config.json')
        
        # Create directories
        os.makedirs(self.model_folder, exist_ok=True)
        os.makedirs(self.data_folder, exist_ok=True)
        
        # Initialize MediaPipe with SSL error handling
        self.mp_pose = mp.solutions.pose
        try:
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=2,  # Higher complexity for better accuracy
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.pose_available = True
        except Exception as e:
            print(f"⚠️  MediaPipe Pose initialization failed: {e}")
            print("   Falling back to basic arm detection...")
            self.pose = None
            self.pose_available = False
        
        # Arm movement classes
        self.arm_classes = [
            'left_arm_raised',      # Left arm pointing/raised
            'right_arm_raised',     # Right arm pointing/raised
            'both_arms_neutral',    # Both arms down/neutral
            'left_arm_pointing',    # Left arm pointing at fighter
            'right_arm_pointing',   # Right arm pointing at fighter
            'arms_crossed',         # Arms crossed (stop signal)
            'arms_apart',          # Arms spread apart (combate)
            'no_pose_detected'     # No clear pose detected
        ]
        
        # Key pose landmarks for arm analysis
        self.key_landmarks = [
            self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
            self.mp_pose.PoseLandmark.LEFT_ELBOW,
            self.mp_pose.PoseLandmark.RIGHT_ELBOW,
            self.mp_pose.PoseLandmark.LEFT_WRIST,
            self.mp_pose.PoseLandmark.RIGHT_WRIST,
            self.mp_pose.PoseLandmark.LEFT_HIP,
            self.mp_pose.PoseLandmark.RIGHT_HIP,
            self.mp_pose.PoseLandmark.NOSE,  # Reference point
        ]
        
        print("✅ Arm Movement ML System initialized")
    
    def extract_arm_features(self, landmarks):
        """Extract arm movement features from pose landmarks"""
        try:
            if not landmarks:
                return None
            
            features = []
            
            # Get key landmark coordinates
            coords = {}
            for landmark_idx in self.key_landmarks:
                landmark = landmarks[landmark_idx.value]
                coords[landmark_idx.name] = {
                    'x': landmark.x,
                    'y': landmark.y,
                    'z': landmark.z,
                    'visibility': landmark.visibility
                }
            
            # Calculate relative positions (normalized to shoulder width)
            left_shoulder = coords['LEFT_SHOULDER']
            right_shoulder = coords['RIGHT_SHOULDER']
            shoulder_width = np.sqrt(
                (left_shoulder['x'] - right_shoulder['x'])**2 + 
                (left_shoulder['y'] - right_shoulder['y'])**2
            )
            
            if shoulder_width < 0.01:  # Too small, invalid pose
                return None
            
            # 1. Arm angles (relative to body)
            # Left arm angle
            left_elbow = coords['LEFT_ELBOW']
            left_wrist = coords['LEFT_WRIST']
            left_arm_vector = np.array([
                left_wrist['x'] - left_shoulder['x'],
                left_wrist['y'] - left_shoulder['y']
            ])
            left_arm_angle = np.arctan2(left_arm_vector[1], left_arm_vector[0])
            features.extend([left_arm_angle, np.linalg.norm(left_arm_vector)])
            
            # Right arm angle
            right_elbow = coords['RIGHT_ELBOW']
            right_wrist = coords['RIGHT_WRIST']
            right_arm_vector = np.array([
                right_wrist['x'] - right_shoulder['x'],
                right_wrist['y'] - right_shoulder['y']
            ])
            right_arm_angle = np.arctan2(right_arm_vector[1], right_arm_vector[0])
            features.extend([right_arm_angle, np.linalg.norm(right_arm_vector)])
            
            # 2. Elbow bend angles
            # Left elbow bend
            left_upper_arm = np.array([
                left_elbow['x'] - left_shoulder['x'],
                left_elbow['y'] - left_shoulder['y']
            ])
            left_forearm = np.array([
                left_wrist['x'] - left_elbow['x'],
                left_wrist['y'] - left_elbow['y']
            ])
            left_elbow_angle = np.arccos(np.clip(
                np.dot(left_upper_arm, left_forearm) / 
                (np.linalg.norm(left_upper_arm) * np.linalg.norm(left_forearm) + 1e-6),
                -1.0, 1.0
            ))
            features.append(left_elbow_angle)
            
            # Right elbow bend
            right_upper_arm = np.array([
                right_elbow['x'] - right_shoulder['x'],
                right_elbow['y'] - right_shoulder['y']
            ])
            right_forearm = np.array([
                right_wrist['x'] - right_elbow['x'],
                right_wrist['y'] - right_elbow['y']
            ])
            right_elbow_angle = np.arccos(np.clip(
                np.dot(right_upper_arm, right_forearm) / 
                (np.linalg.norm(right_upper_arm) * np.linalg.norm(right_forearm) + 1e-6),
                -1.0, 1.0
            ))
            features.append(right_elbow_angle)
            
            # 3. Wrist heights relative to shoulders
            left_wrist_height = (left_wrist['y'] - left_shoulder['y']) / shoulder_width
            right_wrist_height = (right_wrist['y'] - right_shoulder['y']) / shoulder_width
            features.extend([left_wrist_height, right_wrist_height])
            
            # 4. Arm spread (distance between wrists)
            wrist_distance = np.sqrt(
                (left_wrist['x'] - right_wrist['x'])**2 + 
                (left_wrist['y'] - right_wrist['y'])**2
            ) / shoulder_width
            features.append(wrist_distance)
            
            # 5. Body orientation features
            nose = coords['NOSE']
            left_hip = coords['LEFT_HIP']
            right_hip = coords['RIGHT_HIP']
            
            # Torso angle
            torso_vector = np.array([
                (left_shoulder['x'] + right_shoulder['x'])/2 - (left_hip['x'] + right_hip['x'])/2,
                (left_shoulder['y'] + right_shoulder['y'])/2 - (left_hip['y'] + right_hip['y'])/2
            ])
            torso_angle = np.arctan2(torso_vector[1], torso_vector[0])
            features.append(torso_angle)
            
            # 6. Visibility scores (confidence of detection)
            left_arm_visibility = (left_shoulder['visibility'] + left_elbow['visibility'] + left_wrist['visibility']) / 3
            right_arm_visibility = (right_shoulder['visibility'] + right_elbow['visibility'] + right_wrist['visibility']) / 3
            features.extend([left_arm_visibility, right_arm_visibility])
            
            # Total: 13 features
            return np.array(features)
            
        except Exception as e:
            print(f"❌ Error extracting arm features: {e}")
            return None
    
    def classify_arm_movement(self, features):
        """Classify arm movement based on extracted features"""
        if features is None or len(features) != 13:
            return 'no_pose_detected', 0.0
        
        try:
            # Rule-based classification (can be enhanced with ML)
            left_arm_angle, left_arm_length, right_arm_angle, right_arm_length = features[:4]
            left_elbow_angle, right_elbow_angle = features[4:6]
            left_wrist_height, right_wrist_height = features[6:8]
            wrist_distance = features[8]
            torso_angle = features[9]
            left_visibility, right_visibility = features[10:12]
            
            # Confidence based on visibility
            confidence = (left_visibility + right_visibility) / 2
            
            if confidence < 0.5:
                return 'no_pose_detected', confidence
            
            # Classify based on arm positions
            left_raised = left_wrist_height < -0.2  # Wrist above shoulder
            right_raised = right_wrist_height < -0.2
            
            # Arms spread apart (combate signal)
            if wrist_distance > 1.5 and not left_raised and not right_raised:
                return 'arms_apart', confidence
            
            # Arms crossed or close together (stop signal)
            if wrist_distance < 0.5:
                return 'arms_crossed', confidence
            
            # Single arm raised/pointing
            if left_raised and not right_raised:
                if left_elbow_angle > 2.5:  # Arm extended
                    return 'left_arm_pointing', confidence
                else:
                    return 'left_arm_raised', confidence
            
            if right_raised and not left_raised:
                if right_elbow_angle > 2.5:  # Arm extended
                    return 'right_arm_pointing', confidence
                else:
                    return 'right_arm_raised', confidence
            
            # Both arms neutral
            return 'both_arms_neutral', confidence
            
        except Exception as e:
            print(f"❌ Error classifying arm movement: {e}")
            return 'no_pose_detected', 0.0
    
    def analyze_frame_for_arms(self, frame):
        """Analyze a single frame for arm movements"""
        try:
            if not self.pose_available or self.pose is None:
                return {
                    'arm_movement': 'no_pose_detected',
                    'confidence': 0.0,
                    'features': None,
                    'landmarks_detected': False
                }
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return {
                    'arm_movement': 'no_pose_detected',
                    'confidence': 0.0,
                    'features': None,
                    'landmarks_detected': False
                }
            
            # Extract features
            features = self.extract_arm_features(results.pose_landmarks.landmark)
            
            if features is None:
                return {
                    'arm_movement': 'no_pose_detected',
                    'confidence': 0.0,
                    'features': None,
                    'landmarks_detected': True
                }
            
            # Classify arm movement
            arm_movement, confidence = self.classify_arm_movement(features)
            
            return {
                'arm_movement': arm_movement,
                'confidence': confidence,
                'features': features.tolist(),
                'landmarks_detected': True,
                'pose_landmarks': results.pose_landmarks
            }
            
        except Exception as e:
            print(f"❌ Error analyzing frame for arms: {e}")
            return {
                'arm_movement': 'no_pose_detected',
                'confidence': 0.0,
                'features': None,
                'landmarks_detected': False
            }
    
    def collect_training_data_from_video(self, video_path, label, frames_per_second=2):
        """Collect training data from a video with known arm movements"""
        try:
            print(f"📊 Collecting training data from: {video_path}")
            
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"❌ Cannot open video: {video_path}")
                return 0
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_interval = int(fps / frames_per_second)
            
            training_data = []
            frame_number = 0
            collected_frames = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_number % frame_interval == 0:
                    # Analyze frame
                    analysis = self.analyze_frame_for_arms(frame)
                    
                    if analysis['landmarks_detected'] and analysis['features']:
                        training_sample = {
                            'features': analysis['features'],
                            'label': label,
                            'confidence': analysis['confidence'],
                            'timestamp': frame_number / fps,
                            'source_video': os.path.basename(video_path)
                        }
                        training_data.append(training_sample)
                        collected_frames += 1
                
                frame_number += 1
            
            cap.release()
            
            # Save training data
            data_filename = f"arm_training_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            data_path = os.path.join(self.data_folder, data_filename)
            
            with open(data_path, 'w') as f:
                json.dump(training_data, f, indent=2)
            
            print(f"✅ Collected {collected_frames} training samples for '{label}'")
            return collected_frames
            
        except Exception as e:
            print(f"❌ Error collecting training data: {e}")
            return 0
    
    def train_random_forest_model(self):
        """Train a Random Forest model for arm movement classification"""
        try:
            print("🤖 Training Random Forest model for arm movements...")
            
            # Load all training data
            X, y = self._load_training_data()
            
            if len(X) == 0:
                print("❌ No training data found")
                return None
            
            print(f"📊 Training data: {len(X)} samples, {len(set(y))} classes")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train Random Forest
            rf_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced'
            )
            rf_model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            train_score = rf_model.score(X_train_scaled, y_train)
            test_score = rf_model.score(X_test_scaled, y_test)
            
            print(f"✅ Model trained!")
            print(f"   Training accuracy: {train_score:.3f}")
            print(f"   Test accuracy: {test_score:.3f}")
            
            # Save model and scaler
            with open(self.rf_model_path, 'wb') as f:
                pickle.dump(rf_model, f)
            
            with open(self.scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
            
            # Save model config
            config = {
                'model_type': 'RandomForest',
                'classes': list(set(y)),
                'feature_count': len(X[0]),
                'training_samples': len(X_train),
                'test_samples': len(X_test),
                'train_accuracy': float(train_score),
                'test_accuracy': float(test_score),
                'trained_at': datetime.now().isoformat()
            }
            
            with open(self.config_path, 'w') as f:
                json.dump(config, f, indent=2)
            
            return rf_model, scaler
            
        except Exception as e:
            print(f"❌ Error training Random Forest model: {e}")
            return None
    
    def _load_training_data(self):
        """Load all training data from data folder"""
        X, y = [], []
        
        if not os.path.exists(self.data_folder):
            return X, y
        
        for filename in os.listdir(self.data_folder):
            if filename.endswith('.json'):
                filepath = os.path.join(self.data_folder, filename)
                
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                    
                    for sample in data:
                        if 'features' in sample and 'label' in sample:
                            X.append(sample['features'])
                            y.append(sample['label'])
                            
                except Exception as e:
                    print(f"⚠️  Error loading {filename}: {e}")
        
        return np.array(X), np.array(y)
    
    def predict_arm_movement(self, frame):
        """Predict arm movement for a single frame using trained model"""
        try:
            # Check if model exists
            if not os.path.exists(self.rf_model_path) or not os.path.exists(self.scaler_path):
                # Fall back to rule-based classification
                analysis = self.analyze_frame_for_arms(frame)
                return analysis['arm_movement'], analysis['confidence']
            
            # Load model and scaler
            with open(self.rf_model_path, 'rb') as f:
                model = pickle.load(f)
            
            with open(self.scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            
            # Analyze frame
            analysis = self.analyze_frame_for_arms(frame)
            
            if not analysis['landmarks_detected'] or not analysis['features']:
                return 'no_pose_detected', 0.0
            
            # Make prediction
            features = np.array(analysis['features']).reshape(1, -1)
            features_scaled = scaler.transform(features)
            
            prediction = model.predict(features_scaled)[0]
            probabilities = model.predict_proba(features_scaled)[0]
            confidence = max(probabilities)
            
            return prediction, confidence
            
        except Exception as e:
            print(f"❌ Error predicting arm movement: {e}")
            return 'no_pose_detected', 0.0

# Global instance
arm_ml_system = ArmMovementMLSystem()

def analyze_arm_movement(frame):
    """Analyze arm movement in a frame"""
    return arm_ml_system.predict_arm_movement(frame)

def train_arm_movement_model():
    """Train the arm movement model"""
    return arm_ml_system.train_random_forest_model()

if __name__ == '__main__':
    print("🤖 Arm Movement ML System")
    print("=" * 50)
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    print("📷 Testing arm movement detection with webcam...")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip frame for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Analyze arm movement
        arm_movement, confidence = arm_ml_system.predict_arm_movement(frame)
        
        # Display result
        cv2.putText(frame, f"Arm Movement: {arm_movement}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Confidence: {confidence:.3f}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Arm Movement Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()